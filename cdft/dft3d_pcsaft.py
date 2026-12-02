import numpy as np
import torch
from scipy.special import spherical_jn
from .pcsaft_eos import pcsaft, mixing_tensors, horner, normalize_q
from .solvers import *
from .dft3d import fft_points

torch.set_default_dtype(torch.float64)
psi = 1.3862
pi = np.pi

def lancsoz(kx, ky, kz, M):
    return np.sinc(kx/M[0])*np.sinc(ky/M[1])*np.sinc(kz/M[2])

class dft_core():

    def __init__(self, pcsaft_parameters, temperature, system_size, angles, points, device,
                 analytic_derivative=True):

        # analytic_derivative=True : dF_ex/drho in closed form (default, fastest)
        # analytic_derivative=False: dF_ex/drho by autograd over helmholtz_functional
        self.analytic_derivative = analytic_derivative

        self.pcsaft_parameters = pcsaft_parameters
        self.T = temperature
        self.system_size = system_size
        self.points = points
        self.device = device

        self.kB = 1.380649e-23
        self.NA = 6.02214076e23

        m0 = pcsaft_parameters['m']
        sigma0 = pcsaft_parameters['sigma']
        epsilon0 = pcsaft_parameters['epsilon']
        self.q = normalize_q(pcsaft_parameters.get('q', None))
        self.Nc = len(m0)

        d0 = sigma0*(1.0-0.12*np.exp(-3.0*epsilon0/self.T))
        q2_0 = None
        if self.q is not None:
            q2_0 = 1e-19*self.q**2/(m0*epsilon0*self.kB*sigma0**5)

        C = mixing_tensors(m0, sigma0, epsilon0, self.T, q2=q2_0,device=device)
        self.C = C
        self.m = C['m']
        self.sigma = C['sigma']
        self.epsilon = C['epsilon']
        self.sigma_ij = C['sigma_ij']
        self.epsilon_ij = C['epsilon_ij']
        self.d = d0.to(device=device)
        self.R = 0.5*self.d
        if q2_0 is not None:
            self.q2 = C['q2']

        # is this a pure spherical fluid? then the chain term vanishes
        self.spherical = (self.Nc == 1 and float(self.m[0]) == 1.0)

        # upper bounds of the packing fractions (FMT n3, chain zeta3 and
        # dispersive etabar)
        self.n3_max = 1.0-1e-15
        self.zeta3_max = 1.0-1e-15
        self.eta_max = 1.0-1e-15

        # --- grid ------------------------------------------------------
        self.grid_shape = tuple(int(p) for p in points)
        self.shape = (self.Nc,)+self.grid_shape          # shape of rho
        self.npoints = self.Nc*int(np.prod(self.grid_shape))
        self.sqrt_npoints = np.sqrt(self.npoints)

        if angles is not None:
            self.alpha, self.beta, self.gamma = angles
            self.orthogonal = False

            cos_alpha = np.cos(self.alpha)
            cos_beta = np.cos(self.beta)
            cos_gamma = np.cos(self.gamma)
            sin_gamma = np.sin(self.gamma)

            zeta = (cos_alpha-cos_beta*cos_gamma)/sin_gamma

            self.H = torch.tensor([
                [1.0, cos_gamma, cos_beta],
                [0.0, sin_gamma, zeta],
                [0.0, 0.0, np.sqrt(1.0-cos_beta**2-zeta**2)]
            ], device=device)

            self.H_T = self.H.T
            self.H_inv_T = torch.linalg.inv(self.H_T)
            self.det_H = sin_gamma*np.sqrt(1.0-cos_beta**2-zeta**2)
        else:
            self.orthogonal = True
            self.H = torch.tensor([
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]
            ], device=device)
            self.det_H = 1.0

        # det_H e o fator de volume da celula inclinada (1 se ortogonal).
        # Sem ele, N, F e Omega saiam multiplicados por 1/det_H -- +15.5 %
        # numa celula hexagonal (gama = 120 graus). O perfil de densidade
        # nao era afetado: as convolucoes e o residuo de Euler-Lagrange nao
        # dependem desse volume.
        self.system_volume = self.system_size.prod()*self.det_H
        self.cell_size = system_size/points
        self.cell_volume = self.cell_size.prod()*self.det_H

        # Spatial grid in skewed coordinates
        n = self.grid_shape
        u = torch.linspace(0.5*self.cell_size[0], system_size[0]-0.5*self.cell_size[0], n[0], device=device)
        v = torch.linspace(0.5*self.cell_size[1], system_size[1]-0.5*self.cell_size[1], n[1], device=device)
        w = torch.linspace(0.5*self.cell_size[2], system_size[2]-0.5*self.cell_size[2], n[2], device=device)
        self.U, self.V, self.W = torch.meshgrid(u, v, w, indexing='ij')

        # Transform to cartesian coordinates
        s = torch.stack([self.U, self.V, self.W], dim=0)
        r = torch.einsum('ij,j...->i...', self.H, s)
        self.X, self.Y, self.Z = r[0], r[1], r[2]

        ku = np.fft.fftfreq(n[0], d=self.cell_size[0])
        kv = np.fft.fftfreq(n[1], d=self.cell_size[1])
        kw = np.fft.rfftfreq(n[2], d=self.cell_size[2])

        # Transform to cartesian frequency space
        Ku, Kv, Kw = np.meshgrid(ku, kv, kw, indexing='ij')

        if self.orthogonal:
            Kx = Ku
            Ky = Kv
            Kz = Kw
            del self.U, self.V, self.W
        else:
            Kx = Ku
            Ky = (Kv-Ku*cos_gamma)/sin_gamma
            Kz = (Ku*(zeta*cos_gamma/sin_gamma-cos_beta)\
                    -Kv*zeta/sin_gamma+Kw)/np.sqrt(1.0-cos_beta**2-zeta**2)

        K = np.sqrt(Kx**2+Ky**2+Kz**2)
        kcut = (np.asarray(self.grid_shape)//2+1)/self.system_size
        lanczos_term = lancsoz(Ku, Kv, Kw, kcut)
        Rn = d0.numpy()*0.5 if hasattr(d0, 'numpy') else np.asarray(0.5*d0)

        shape_k = K.shape
        w2_hat = np.empty((self.Nc,)+shape_k)
        w3_hat = np.empty_like(w2_hat)
        w2hc_hat = np.empty_like(w2_hat)
        w3hc_hat = np.empty_like(w2_hat)
        wdisp_hat = np.empty_like(w2_hat)

        for i in range(self.Nc):
            Ri = float(Rn[i])
            j0_2 = spherical_jn(0, 2.*pi*Ri*K)
            j2_2 = spherical_jn(2, 2.*pi*Ri*K)
            j0_4 = spherical_jn(0, 4.*pi*Ri*K)
            j2_4 = spherical_jn(2, 4.*pi*Ri*K)
            j0_4p = spherical_jn(0, 4.*pi*psi*Ri*K)
            j2_4p = spherical_jn(2, 4.*pi*psi*Ri*K)
            w2_hat[i] = 4.0*pi*Ri**2*j0_2*lanczos_term
            w3_hat[i] = (4./3.)*pi*Ri**3*(j0_2+j2_2)*lanczos_term
            w2hc_hat[i] = j0_4*lanczos_term
            w3hc_hat[i] = (j0_4+j2_4)*lanczos_term
            wdisp_hat[i] = (j0_4p+j2_4p)*lanczos_term

        kvec = 2.0*pi*np.stack([Kx, Ky, Kz])
        
        if self.orthogonal:
            if n[0] % 2 == 0:
                kvec[0, n[0]//2, :, :] = 0.0
            if n[1] % 2 == 0:
                kvec[1, :, n[1]//2, :] = 0.0
            if n[2] % 2 == 0:
                kvec[2, :, :, -1] = 0.0
        else:
            if n[0] % 2 == 0:
                kvec[:, n[0]//2, :, :] = 0.0
            if n[1] % 2 == 0:
                kvec[:, :, n[1]//2, :] = 0.0
            if n[2] % 2 == 0:
                kvec[:, :, :, -1] = 0.0

        self.w2_hat = torch.tensor(w2_hat, device=device)
        self.w3_hat = torch.tensor(w3_hat, device=device)
        self.w2hc_hat = torch.tensor(w2hc_hat, device=device)
        self.w3hc_hat = torch.tensor(w3hc_hat, device=device)
        self.wdisp_hat = torch.tensor(wdisp_hat, device=device)
        self.kvec = torch.tensor(kvec, device=device)

        # (..., 1) views (no copy) used by the analytic derivative, which
        # multiplies the real view of the spectra
        self.w2_hat_r = self.w2_hat.unsqueeze(-1)
        self.w3_hat_r = self.w3_hat.unsqueeze(-1)
        self.w2hc_hat_r = self.w2hc_hat.unsqueeze(-1)
        self.w3hc_hat_r = self.w3hc_hat.unsqueeze(-1)
        self.wdisp_hat_r = self.wdisp_hat.unsqueeze(-1)
        self.kvec_r = self.kvec.unsqueeze(-1)

        del ku, kv, kw, Kx, Ky, Kz, K, lanczos_term, kvec
        del w2_hat, w3_hat, w2hc_hat, w3hc_hat, wdisp_hat

        # broadcast helpers
        self._m4 = self.m[:, None, None, None]
        self._d4 = self.d[:, None, None, None]
        self._R4 = self.R[:, None, None, None]

        # Coefficients c[i,a] of the linear maps rho_i -> n_a (weighted
        # densities) and, transposed, dPhi/dn_a -> dF/drho_i (adjoint)
        m, d, R = self.m, self.d, self.R
        self._c_w2 = torch.stack([m/(4.*pi*R**2), m/(4.*pi*R), m], dim=1)   # n0, n1, n2
        self._c_w3 = m[:, None]                                            # n3
        self._c_vec = torch.stack([m/(4.*pi*R), m], dim=1)                 # n1vec, n2vec
        self._c_hc3 = (pi/6.)*torch.stack([m*d**2, m*d**3], dim=1)         # zeta2, zeta3
        self._c_eta = (pi/6.)*m*d**3                                       # etabar
        self._c_eta4 = self._c_eta[:, None, None, None]

        # coefficients of d/deta of the eta series (I1, I2 and quadrupole)
        self._da = C['a'][1:]*torch.arange(1, 7, device=device)[:, None]
        self._db = C['b'][1:]*torch.arange(1, 7, device=device)[:, None]
        self._k_q = torch.arange(1, 5, device=device).view(-1, 1, 1, 1, 1)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    def weighted_densities(self):

        self.rho.requires_grad = True

        self.rho_hat = torch.fft.rfftn(self.rho, dim=(1, 2, 3))
        s = self.grid_shape

        ni = self._m4*torch.fft.irfftn(self.rho_hat*self.w2_hat, dim=(1, 2, 3), s=s)
        self.n0 = (ni/(4.*pi*self._R4**2)).sum(dim=0)
        self.n1 = (ni/(4.*pi*self._R4)).sum(dim=0)
        self.n2 = ni.sum(dim=0)

        # n3 and n2vec share the same product rho_hat*w3_hat
        rho_w3 = self.rho_hat*self.w3_hat
        self.n3 = (self._m4*torch.fft.irfftn(rho_w3, dim=(1, 2, 3), s=s)).sum(dim=0) \
            .clamp(max=self.n3_max)
        nivec = self.m[:, None, None, None, None] \
            * torch.fft.irfftn(-1j*(self.kvec[None]*rho_w3[:, None]), dim=(2, 3, 4), s=s)
        self.n1vec = (nivec/(4.*pi*self.R[:, None, None, None, None])).sum(dim=0)
        self.n2vec = nivec.sum(dim=0)

        self.n2_hc = torch.fft.irfftn(self.rho_hat*self.w2hc_hat, dim=(1, 2, 3), s=s)
        self.n3_hc = torch.fft.irfftn(self.rho_hat*self.w3hc_hat, dim=(1, 2, 3), s=s)
        self.ni_disp = torch.fft.irfftn(self.rho_hat*self.wdisp_hat, dim=(1, 2, 3), s=s)

    # -----------------------------------------------------------------
    def helmholtz_functional(self, fmt):

        self.weighted_densities()
        C = self.C

        # ---- Hard-Sphere -------------------------------------------
        one_minus_n3 = 1.0-self.n3
        f1 = -torch.log(one_minus_n3)
        f2 = one_minus_n3.reciprocal()

        n3s = self.n3.clamp(min=1e-4)
        omn3s = 1.0-n3s
        omn3s_sq = omn3s*omn3s
        f4 = torch.where(self.n3 > 1e-4,
                         (n3s+omn3s_sq*torch.log(omn3s))/(36.0*pi*n3s*n3s*omn3s_sq),
                         1/(24*pi)+2/(27*pi)*self.n3+5/(48*pi)*self.n3**2)

        n1_n2 = self.n1*self.n2
        n2_sq = self.n2*self.n2
        n2vec_sq = (self.n2vec*self.n2vec).sum(dim=0).clamp(max=n2_sq)
        n1vec_n2vec = (self.n1vec*self.n2vec).sum(dim=0).clamp(max=n1_n2)

        if fmt == 'WB':
            Phi_hs = f1*self.n0+f2*(n1_n2-n1vec_n2vec)+f4*(n2_sq*self.n2-3.0*self.n2*n2vec_sq)
        elif fmt == 'ASWB':
            xi = (n2vec_sq/n2_sq).clamp(max=1.0-1e-16)
            Phi_hs = f1*self.n0+f2*(n1_n2-n1vec_n2vec)+f4*(self.n2*n2_sq)*(1.0-xi)**3
        else:
            raise ValueError("fmt must be 'WB' or 'ASWB'")

        self.F_hs = Phi_hs.sum()*self.cell_volume

        # ---- Hard-Chain --------------------------------------------
        if self.spherical:
            Phi_hc = torch.zeros_like(Phi_hs)
        else:
            zeta2 = (pi/6.)*torch.einsum('i...,i->...', self.n3_hc, self.m*self.d**2)
            zeta3 = ((pi/6.)*torch.einsum('i...,i->...', self.n3_hc, self.m*self.d**3)) \
                .clamp(max=self.zeta3_max)
            omz = 1.0-zeta3
            dz = self._d4*zeta2
            ydd = 1.0/omz+1.5*dz/omz**2+0.5*dz*dz/omz**3
            ydd_n2 = (ydd*self.n2_hc).clamp(min=1e-15)
            Phi_hc = ((self._m4-1.0)*self.rho
                           * (torch.log(self.rho)-torch.log(ydd_n2))).sum(dim=0)

        self.F_hc = Phi_hc.sum()*self.cell_volume

        # ---- Dispersive --------------------------------------------
        n_disp = self.ni_disp.sum(dim=0)
        xbar = self.ni_disp/n_disp.clamp(min=1e-15)
        mbar = torch.einsum('i...,i->...', xbar, self.m)
        etabar = ((pi/6.0)*torch.einsum('i...,i->...', self.ni_disp, self.m*self.d**3)) \
            .clamp(max=self.eta_max)

        # I1 = sum_i (a0_i + r a1_i + r s a2_i) eta^i, with r and s independent
        # of i: three Horner polynomials instead of 7 pow() kernels each
        r = (mbar-1.0)/mbar
        s_ = (mbar-2.0)/mbar
        ac, bc = C['a'], C['b']
        I1 = horner(ac[:, 0], etabar)+r*horner(ac[:, 1], etabar)+r*s_*horner(ac[:, 2], etabar)
        I2 = horner(bc[:, 0], etabar)+r*horner(bc[:, 1], etabar)+r*s_*horner(bc[:, 2], etabar)

        om_eta = 1.0-etabar
        C1 = (1.0+mbar*(8.0*etabar-2.0*etabar**2)/om_eta**4
              + (1.0-mbar)*(20.0*etabar-27.0*etabar**2+12.0*etabar**3-2.0*etabar**4)
              / (om_eta*(2.0-etabar))**2).reciprocal()

        # A1 and A2 fold m_i m_j (eps_ij/T)^n sigma_ij^3, all constant
        mix1 = torch.einsum('i...,ij,j...->...', xbar, C['A1'], xbar)
        mix2 = torch.einsum('i...,ij,j...->...', xbar, C['A2'], xbar)

        a_disp = (-2.0*I1*mix1-mbar*C1*I2*mix2)*pi*n_disp
        Phi_disp = n_disp*a_disp
        self.F_disp = Phi_disp.sum()*self.cell_volume

        # ---- Quadrupolar -------------------------------------------
        if self.q is None:
            Phi_qq = torch.zeros_like(Phi_disp)
        else:
            # every per-component constant is folded into AB2 and C3 at init,
            # so the 10- and 16-operand einsums collapse to one quadratic and
            # one cubic form per power of eta
            f_q2 = torch.zeros_like(n_disp)
            f_q3 = torch.zeros_like(n_disp)
            p = torch.ones_like(etabar)
            for nn in range(5):
                f_q2 = f_q2+p*torch.einsum('ij,i...,j...->...', C['AB2'][nn], xbar, xbar)
                f_q3 = f_q3+p*torch.einsum('ijk,i...,j...,k...->...', C['C3'][nn], xbar, xbar, xbar)
                if nn < 4:
                    p = p*etabar

            f_q2 = -f_q2*pi*0.5625*n_disp
            f_q3 = f_q3*pi**2*0.5625*n_disp**2
            Phi_qq = n_disp*(f_q2/(1.0-f_q3/f_q2))

        self.F_qq = Phi_qq.sum()*self.cell_volume

        self.F_ex = self.F_hs+self.F_hc+self.F_disp+self.F_qq

    # -----------------------------------------------------------------
    def helmholtz_functional_derivative(self, fmt):

        if self.analytic_derivative:
            self.analytic_functional_derivative(fmt)
            return

        self.helmholtz_functional(fmt)
        self.dF_ex = torch.autograd.grad(self.F_ex, self.rho)[0]
        self.dF_ex = self.dF_ex.detach()/self.cell_volume
        self.rho.requires_grad = False

    # -----------------------------------------------------------------
    # FFT helpers of the analytic derivative. Spectra are handled through
    # their (..., 2) real views: a real weight times a complex tensor would
    # first copy the weight to complex and then do a full complex product
    def _fft(self, x):
        return torch.view_as_real(torch.fft.rfftn(x, dim=(-3, -2, -1)))

    def _ifft(self, x):
        return torch.fft.irfftn(torch.view_as_complex(x), s=self.grid_shape, dim=(-3, -2, -1))

    def _synth(self, spec, coef):
        """Real fields n_a = sum_i coef[i,a] irfft(spec_i), a = 0..K-1, from
        the per-component spectra spec (Nc, ..., 2). The sum over i is taken
        in Fourier space when that needs fewer inverse FFTs (K < Nc)."""
        if coef.shape[1] < self.Nc:
            return self._ifft(torch.einsum('ia,i...->a...', coef, spec).contiguous())
        return torch.einsum('ia,i...->a...', coef, self._ifft(spec))

    def _analyze(self, D, coef):
        """Per-component spectra rfft(sum_a coef[i,a] D_a) of the real fields
        D (K, ...): the adjoint of _synth, with min(Nc, K) FFTs."""
        if self.Nc <= coef.shape[1]:
            return self._fft(torch.einsum('ia,a...->i...', coef, D))
        return torch.einsum('ia,a...->i...', coef, self._fft(D)).contiguous()

    @torch.no_grad()
    def analytic_functional_derivative(self, fmt):
        """dF_ex/drho_i in closed form: same result as autograd over
        helmholtz_functional (clamps included), without the graph in memory.

        dF_ex/drho_i = sum_a (dPhi/dn_a) * w_a,i, summed in Fourier space and
        brought back with a single (batched) inverse FFT. Only the chain term
        has a local part, (m_i-1)(ln rho_i - ln y_i n2hc_i + 1). The energies
        (F_hs, F_hc, F_disp, F_qq) are not computed here; they are evaluated
        once, at the end of equilibrium_density_profile.
        """
        C = self.C
        m4, d4 = self._m4, self._d4

        # ---- weighted densities
        rho_hat = self._fft(self.rho)                           # (Nc, k, 2)
        n0, n1, n2 = self._synth(rho_hat*self.w2_hat_r, self._c_w2)
        rho_w3 = rho_hat*self.w3_hat_r
        n3 = self._synth(rho_w3, self._c_w3)[0]

        # -i k (a+ib) = k b - i k a
        vec = torch.empty((self.Nc, 3)+rho_w3.shape[1:], dtype=rho_w3.dtype, device=rho_w3.device)
        torch.mul(self.kvec, rho_w3[:, None, ..., 1], out=vec[..., 0])
        torch.mul(self.kvec, rho_w3[:, None, ..., 0], out=vec[..., 1])
        vec[..., 1].neg_()
        n1v, n2v = self._synth(vec, self._c_vec)                # (3, grid) each
        del vec, rho_w3

        if not self.spherical:
            n2hc = self._ifft(rho_hat*self.w2hc_hat_r)          # (Nc, grid)
            z2, z3 = self._synth(rho_hat*self.w3hc_hat_r, self._c_hc3)
        ndisp = self._ifft(rho_hat*self.wdisp_hat_r)            # (Nc, grid)
        del rho_hat

        # ---- hard spheres: D_a = dPhi_hs/dn_a
        c36 = 1.0/(36.0*pi)

        n3_over = n3 > self.n3_max
        n3.clamp_(max=self.n3_max)
        f2 = 1.0-n3
        L = torch.log(f2)                   # ln(1-n3) = -f1
        f2.reciprocal_()                    # 1/(1-n3)
        f2_sq = f2*f2

        # f4 and df4/dn3: closed form above 1e-4, series below. Without
        # autograd the unused branch may be inf/nan, so no clamped copy of
        # n3 is needed. Both are kept multiplied by 36 pi (df4 also by -1).
        big = n3 > 1e-4
        i3 = n3.reciprocal()
        Li3 = L*i3
        A = f2_sq+Li3
        f4 = torch.where(big, A*i3, (n3*3.75).add_(8./3.).mul_(n3).add_(1.5))
        A.add_(f2).add_(Li3).mul_(i3).addcmul_(f2, f2_sq, value=-2.0).mul_(i3)
        df4 = torch.where(big, A, (n3*(-7.5)).sub_(8./3.))
        del A, i3, Li3, big

        # f2 (n1 n2 - n1vec.n2vec): where the clamp n1vec.n2vec <= n1 n2 is
        # active the term vanishes, and so does its derivative in n1, n2 and
        # in the vectors
        n1n2 = n1*n2
        dot12 = (n1v*n2v).sum(dim=0)
        g12 = f2.masked_fill(dot12 > n1n2, 0.0)
        D3 = f2_sq.mul_((n1n2-torch.minimum(dot12, n1n2))).addcmul_(f2, n0)
        D0 = L.neg_()
        D1 = g12*n2
        D2 = g12*n1
        D1v = n2v*(-g12)
        D2v = n1v*(-g12)
        del f2, n0, n1, n1n2, dot12, g12, f2_sq, L

        n2_sq = n2*n2
        nv_sq = (n2v*n2v).sum(dim=0)
        nv_over = nv_sq > n2_sq             # where clamp(max=n2_sq) is active
        torch.minimum(nv_sq, n2_sq, out=nv_sq)

        if fmt == 'WB':
            D3.add_(df4.mul_(n2).mul_(torch.add(n2_sq, nv_sq, alpha=-3.0)), alpha=-c36)
            D2.addcmul_(f4, n2_sq-nv_sq, value=3.0*c36)
            ds = f4.mul_(n2).mul_(-3.0*c36)

        elif fmt == 'ASWB':
            xi = nv_sq.div_(n2_sq).clamp_(max=1.0-1e-16)
            om = 1.0-xi
            g = f4.mul_(om).mul_(om)        # f4 (1-xi)^2
            D3.add_(df4.mul_(n2_sq).mul_(n2).mul_(om).mul_(om).mul_(om), alpha=-c36)
            D2.add_(n2_sq*g*(xi+1.0), alpha=3.0*c36)
            ds = g.mul_(n2).mul_(-3.0*c36)
            del xi, om, g

        else:
            raise ValueError("fmt must be 'WB' or 'ASWB'")

        # ds = dPhi/d(n2vec^2). Where the clamp n2vec^2 <= n2^2 is active the
        # dependence moves from n2vec to n2
        ds.mul_(2.0)
        D2.add_(n2.mul_(ds).mul_(nv_over))
        D2v.addcmul_(n2v, ds.masked_fill_(nv_over, 0.0))
        D3.masked_fill_(n3_over, 0.0)
        del f4, df4, n2, n2_sq, nv_sq, nv_over, n3_over, ds, n1v, n2v, n3

        # back to rho_i in Fourier space. The adjoint of the odd kernel
        # -i k w3 is +i k w3, and i (a+ib) = -b + i a
        kd = (self.kvec_r*self._analyze(torch.stack([D1v, D2v]), self._c_vec)).sum(dim=1)
        acc = self._analyze(D3[None], self._c_w3)
        acc[..., 0] -= kd[..., 1]
        acc[..., 1] += kd[..., 0]
        acc *= self.w3_hat_r
        acc.addcmul_(self._analyze(torch.stack([D0, D1, D2]), self._c_w2), self.w2_hat_r)
        del kd, D0, D1, D2, D3, D1v, D2v

        # ---- hard chain: Phi = sum_i (m_i-1) rho_i (ln rho_i - ln Y_i),
        # Y_i = clamp(y_i n2hc_i, min=1e-15), y_i(zeta2, zeta3) the contact
        # value of the cavity function
        local = None
        if not self.spherical:
            z3_over = z3 > self.zeta3_max
            z3.clamp_(max=self.zeta3_max)
            i1 = (1.0-z3).reciprocal_()
            i2 = i1*i1
            i3 = i2*i1
            dz = d4*z2                      # (Nc, grid)
            ydd = (dz*dz).mul_(0.5*i3).addcmul_(dz, i2, value=1.5).add_(i1)
            Y = ydd*n2hc
            off = Y < 1e-15                 # where clamp(min=1e-15) is active
            G = (m4-1.0)*self.rho
            local = (m4-1.0)*(torch.log(self.rho)-torch.log(Y.clamp_(min=1e-15))+1.0)

            # dPhi/dn2hc_i and dPhi/dy_i (zero where Y is clamped)
            Dhc2 = (-G/n2hc).masked_fill_(off, 0.0)
            H = (-G/ydd).masked_fill_(off, 0.0)
            # dy/dzeta2 = d (1.5/(1-z3)^2 + d z2/(1-z3)^3)
            # dy/dzeta3 = 1/(1-z3)^2 + 3 d z2/(1-z3)^3 + 1.5 (d z2)^2/(1-z3)^4
            Z2 = (H*d4*(dz*i3+1.5*i2)).sum(dim=0)
            Z3 = (H*((dz*dz).mul_(1.5*i2*i2).addcmul_(dz, i3, value=3.0).add_(i2))).sum(dim=0)
            Z3.masked_fill_(z3_over, 0.0)
            del i1, i2, i3, dz, ydd, Y, off, G, H, z2, z3, z3_over, n2hc

            acc.addcmul_(self._fft(Dhc2), self.w2hc_hat_r)
            acc.addcmul_(self._analyze(torch.stack([Z2, Z3]), self._c_hc3), self.w3hc_hat_r)
            del Dhc2, Z2, Z3

        # ---- dispersion (+ quadrupole). Both are functions of n = sum_i ni,
        # xbar_i = ni/max(n, 1e-15) and etabar. The derivatives in those three
        # are accumulated as dn, de and X_j = dPhi/dxbar_j, then
        # dPhi/dni_k = dn + de deta/dni_k + (X_k - sum_j X_j xbar_j)/max(n, 1e-15)
        # (the last sum only where the clamp of n is inactive)
        n = ndisp.sum(dim=0)
        n_on = n >= 1e-15
        nc = n.clamp(min=1e-15)
        x = ndisp/nc
        eta = torch.einsum('i...,i->...', ndisp, self._c_eta)
        del ndisp
        mbar = torch.einsum('i...,i->...', x, self.m)
        eta_over = eta > self.eta_max
        eta.clamp_(max=self.eta_max)

        # I1, I2 = sum_k (a0_k + r a1_k + r s a2_k) eta^k, r = 1-1/m, s = 1-2/m
        im = mbar.reciprocal()
        r = 1.0-im
        rs = r*(1.0-2.0*im)
        drs = (3.0-4.0*im)*im*im            # d(r s)/dmbar
        im2 = im*im                         # dr/dmbar

        def series(c, dc):
            P = [horner(c[:, k], eta) for k in range(3)]
            dP = [horner(dc[:, k], eta) for k in range(3)]
            I = P[0]+r*P[1]+rs*P[2]
            Ie = dP[0]+r*dP[1]+rs*dP[2]
            Im = im2*P[1]+drs*P[2]
            return I, Ie, Im

        I1, I1e, I1m = series(C['a'], self._da)
        I2, I2e, I2m = series(C['b'], self._db)
        del r, rs, drs, im, im2

        # C1 = 1/(1 + m u + (1-m) v)
        om_eta = 1.0-eta
        tw_eta = 2.0-eta
        e2 = eta*eta
        u = (8.0*eta-2.0*e2)/om_eta**4
        v = (20.0*eta-27.0*e2+12.0*e2*eta-2.0*e2*e2)/(om_eta*tw_eta)**2
        du = (8.0+20.0*eta-4.0*e2)/om_eta**5
        dv = (40.0-48.0*eta+12.0*e2+2.0*e2*eta)/(om_eta*tw_eta)**3
        C1 = (1.0+mbar*u+(1.0-mbar)*v).reciprocal_()
        C1_sq = C1*C1
        C1m = -C1_sq*(u-v)
        C1e = -C1_sq*(mbar*du+(1.0-mbar)*dv)
        del om_eta, tw_eta, e2, u, v, du, dv, C1_sq

        A1x = torch.einsum('ij,j...->i...', C['A1'], x)
        A2x = torch.einsum('ij,j...->i...', C['A2'], x)
        mix1 = (x*A1x).sum(dim=0)
        mix2 = (x*A2x).sum(dim=0)

        # Phi_disp = n^2 B,  B = -pi (2 I1 mix1 + m C1 I2 mix2)
        mCI2 = mbar*C1*I2
        B = -pi*(2.0*I1*mix1+mCI2*mix2)
        Bm = -pi*(2.0*I1m*mix1+(C1*I2+mbar*(C1m*I2+C1*I2m))*mix2)
        Be = -pi*(2.0*I1e*mix1+mbar*(C1e*I2+C1*I2e)*mix2)
        n_sq = n*n
        dn = 2.0*n*B
        de = n_sq*Be
        a_m = n_sq*Bm
        a_1 = (-4.0*pi)*n_sq*I1
        a_2 = (-2.0*pi)*n_sq*mCI2
        X = a_m*m4+a_1*A1x+a_2*A2x
        Xx = a_m*mbar+a_1*mix1+a_2*mix2
        del I1, I1e, I1m, I2, I2e, I2m, C1, C1m, C1e, A1x, A2x, mix1, mix2
        del mCI2, B, Bm, Be, a_m, a_1, a_2

        if self.q is not None:
            # J2 = sum_k eta^k x AB2_k x,  J3 = sum_k eta^k C3_k x x x
            # Phi_qq = n Q^2/(Q-T),  Q = -alpha n J2,  T = beta n^2 J3
            alpha = 0.5625*pi
            beta = 0.5625*pi**2
            y2 = torch.einsum('kij,j...->ki...', C['AB2'], x)          # (5, Nc, grid)
            y3 = torch.einsum('kijl,j...,l...->ki...', C['C3'], x, x)
            V2 = horner(y2, eta)
            V3 = horner(y3, eta)
            J2 = (x*V2).sum(dim=0)
            J3 = (x*V3).sum(dim=0)
            J2e = (x*horner(y2[1:]*self._k_q, eta)).sum(dim=0)
            J3e = (x*horner(y3[1:]*self._k_q, eta)).sum(dim=0)
            del y2, y3

            Q = (-alpha)*n*J2
            T = beta*n_sq*J3
            den = (Q-T).reciprocal_()
            QD = Q*den
            gT = n*QD*QD                     # dPhi/dT
            gQ = n*QD*(Q-2.0*T)*den          # dPhi/dQ
            dn += Q*QD+gQ*((-alpha)*J2)+gT*(2.0*beta*n*J3)
            de += gQ*((-alpha)*n*J2e)+gT*(beta*n_sq*J3e)
            aq2 = gQ*((-2.0*alpha)*n)
            aq3 = gT*(3.0*beta*n_sq)
            X += aq2*V2+aq3*V3
            Xx += aq2*J2+aq3*J3
            del V2, V3, J2, J3, J2e, J3e, Q, T, den, QD, gT, gQ, aq2, aq3

        de.masked_fill_(eta_over, 0.0)
        Xx.mul_(n_on)
        Ddisp = X.sub_(Xx).div_(nc).add_(dn).addcmul_(de, self._c_eta4)
        del n, n_on, nc, x, mbar, eta, eta_over, n_sq, dn, de, X, Xx

        acc.addcmul_(self._fft(Ddisp), self.wdisp_hat_r)
        del Ddisp

        self.dF_ex = self._ifft(acc)
        if local is not None:
            self.dF_ex += local

    def euler_lagrange(self, lnrho, fmt='ASWB'):

        self.helmholtz_functional_derivative(fmt)

        # one new tensor per call, everything else in place
        if self.N_target is None:
            # grand canonical: (mu-lnrho-dF_ex-Vext)*valid
            res = torch.add(self.dF_ex, self.Vext)
            self.res = res.add_(lnrho).neg_().add_(self.mu[:, None, None, None]).mul_(self.valid)
        else:
            # canonical: mu_i fixed by N_i = sum_valid rho_i cell_volume
            g = torch.add(self.dF_ex, self.Vext).neg_()
            g_valid = torch.where(self.valid, g, self._neg_inf)
            self.mu = (torch.log(self.N_target)-np.log(self.cell_volume)
                       - torch.logsumexp(g_valid.reshape(self.Nc, -1), dim=1))
            self.res = g.add_(self.mu[:, None, None, None]).sub_(lnrho).mul_(self.valid)

    def loss(self):
        return torch.linalg.vector_norm(self.res)/self.sqrt_npoints

    # -----------------------------------------------------------------
    def initial_condition(self, bulk_density, composition, Vext, potential_cutoff=50.0,
                          model='bulk'):

        self.rhob = (bulk_density*composition)
        self.eos = pcsaft(self.pcsaft_parameters, self.T)
        self.mu_id = torch.log(self.rhob)
        self.mu_ex = self.eos.chemical_potential(bulk_density, composition)
        self.mu = (self.mu_id+self.mu_ex).to(device=self.device)
        self.rhob = self.rhob.to(device=self.device)

        self.Vext = (Vext/self.T).to(device=self.device)
        self.excluded = self.Vext >= potential_cutoff
        self.valid = self.Vext < potential_cutoff
        self.Vext[self.excluded] = potential_cutoff

        self.N_target = None
        self._neg_inf = torch.tensor(float('-inf'), device=self.device)

        self.rho = torch.empty(self.shape, device=self.device)
        if model == 'bulk':
            self.rho[:] = self.rhob[:, None, None, None]
        elif model == 'ideal':
            self.rho = self.rhob[:, None, None, None]*torch.exp(-self.Vext)
        else:
            raise ValueError("model must be 'bulk' or 'ideal'")

    def equilibrium_density_profile(self, bulk_density=None, composition=None, fmt='ASWB',
                                    solver='anderson', alpha0=0.2, dt=0.1,
                                    anderson_mmax=10, anderson_damping=0.1,
                                    tol=1e-6, max_it=1000, logoutput=False, N_target=None):
        """Grand canonical with bulk_density and composition; canonical with
        N_target, the number of molecules of each component (Nc values)."""

        self.fmt = fmt

        if N_target is None:
            self.N_target = None
            if bulk_density is None or composition is None:
                raise ValueError("bulk density and composition are mandatory without N_target!")
            self.rhob = (bulk_density*composition)
            self.mu_id = torch.log(self.rhob)
            self.mu_ex = self.eos.chemical_potential(bulk_density, composition)
            self.mu = (self.mu_id+self.mu_ex).to(device=self.device)
            self.rhob = self.rhob.to(device=self.device)
        else:
            self.N_target = torch.as_tensor(N_target, dtype=torch.get_default_dtype(),
                                            device=self.device).reshape(-1)
            if self.N_target.numel() != self.Nc:
                raise ValueError("N_target must have one value per component (%d)" % self.Nc)

        self.rho = self.rho.detach().clone()
        self.rho[self.excluded] = 1e-15

        if solver == 'picard':
            picard(self, alpha0, tol, max_it, logoutput)

        elif solver == 'picard_ls':
            picard_line_search(self, alpha0, tol, max_it, logoutput)

        elif solver == 'anderson':
            anderson(self, anderson_mmax, anderson_damping, tol, max_it, logoutput)

        elif solver == 'fire':
            fire(self, alpha0, dt, tol, max_it, logoutput)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.error = self.error.cpu()

        if self.analytic_derivative:
            # the analytic derivative does not build the energies: do it once
            with torch.no_grad():
                self.helmholtz_functional(fmt)
            self.rho.requires_grad = False

        self.total_molecules = (self.rho*self.valid).sum(dim=(1,2,3)).cpu()*self.cell_volume

        self.F_id = (self.rho*(torch.log(self.rho)-1.0)).sum()*self.cell_volume
        self.F_ext = (self.rho*self.Vext).sum()*self.cell_volume

        self.F_intr = self.F_id+self.F_ex.detach()
        self.F = self.F_intr+self.F_ext
        self.Omega = self.F-(self.mu*self.total_molecules.to(self.F.device)).sum()

        self.N_target = None
