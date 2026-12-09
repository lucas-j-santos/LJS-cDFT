import numpy as np
import torch

torch.set_default_dtype(torch.float64)

kB = 1.380649e-23
NA = 6.02214076e23
pi = torch.pi
ETA_MAX = 0.9          # upper end of the density grids (packing fraction)

a = torch.tensor([
    [0.91056314451539, -0.30840169182720, -0.09061483509767],
    [0.63612814494991, 0.18605311591713, 0.45278428063920],
    [2.68613478913903, -2.50300472586548, 0.59627007280101],
    [-26.5473624914884, 21.4197936296668, -1.72418291311787],
    [97.7592087835073, -65.2558853303492, -4.13021125311661],
    [-159.591540865600, 83.3186804808856, 13.7766318697211],
    [91.2977740839123, -33.7469229297323, -8.67284703679646]
    ])

b = torch.tensor([
    [0.72409469413165, -0.57554980753450, 0.09768831158356],
    [2.23827918609380, 0.69950955214436, -0.25575749816100],
    [-4.00258494846342, 3.89256733895307, -9.15585615297321],
    [-21.00357681484648, -17.21547164777212, 20.64207597439724],
    [26.8556413626615, 192.6722644652495, -38.80443005206285],
    [206.5513384066188, -161.8264616487648, 93.6267740770146],
    [-355.60235612207947, -165.2076934555607, -29.66690558514725]
    ])

aq = torch.tensor([
    [1.237830788, 1.285410878, 1.794295401],
    [2.435503144, -11.46561451, 0.769510293],
    [1.633090469, 22.08689285, 7.264792255],
    [-1.611815241, 7.46913832, 94.48669892],
    [6.977118504, -17.19777208, -77.1484579]])

bq = torch.tensor([
    [0.454271755, -0.813734006, 6.868267516],
    [-4.501626435, 10.06402986, -5.173223765],
    [3.585886783, -10.87663092, -17.2402066],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0]
    ])

cq = torch.tensor([
    [-0.500043713, 2.000209381, 3.135827145],
    [6.531869153, -6.78386584, 7.247588801],
    [-16.01477983, 20.38324603, 3.075947834],
    [14.42597018, -10.89598394, 0.0],
    [0.0, 0.0, 0.0]
    ])

def normalize_q(q):

    if q is None:
        return None
    q = torch.as_tensor(q, dtype=torch.get_default_dtype())
    if bool((q == 0).all()):
        return None
    return q

def mixing_tensors(m, sigma, epsilon, T, q2=None, device=None, m_cap=None, kij=None):
    """Combining rules and T-dependent coefficient tensors.

    kij: (Nc, Nc) binary interaction parameters, eps_ij = sqrt(eps_i eps_j)(1 - k_ij)
    in the dispersion term (Gross & Sadowski 2001, eq 24); None means zero. The
    quadrupolar term keeps sqrt(eps_i eps_j).
    """

    m = m.to(device=device)
    sigma = sigma.to(device=device)
    epsilon = epsilon.to(device=device)
    Nc = len(m)

    m_ij = torch.sqrt(m[:, None]*m[None, :])
    sigma_ij = 0.5*(sigma[:, None]+sigma[None, :])
    epsilon_ij = torch.sqrt(epsilon[:, None]*epsilon[None, :])
    m_ijk = (m[:, None, None]*m[None, :, None]*m[None, None, :])**(1.0/3.0)
    if m_cap is not None:
        m_ij = m_ij.clamp(max=m_cap)
        m_ijk = m_ijk.clamp(max=m_cap)
    eps_ij_T = epsilon_ij/T
    if kij is None:
        eps_disp_T = eps_ij_T
    else:
        eps_disp_T = eps_ij_T*(1.0-torch.as_tensor(kij, dtype=eps_ij_T.dtype).to(device=device))

    r_ij = (m_ij-1.0)/m_ij
    s_ij = (m_ij-2.0)/m_ij
    r_ijk = (m_ijk-1.0)/m_ijk
    s_ijk = (m_ijk-2.0)/m_ijk

    aq_d = aq.to(device=device)
    bq_d = bq.to(device=device)
    cq_d = cq.to(device=device)

    anij = (r_ij[None]*(s_ij[None]*aq_d[:, 2, None, None]+aq_d[:, 1, None, None])
            + aq_d[:, 0, None, None])
    bnij = (r_ij[None]*(s_ij[None]*bq_d[:, 2, None, None]+bq_d[:, 1, None, None])
            + bq_d[:, 0, None, None])
    cnijk = (r_ijk[None]*(s_ijk[None]*cq_d[:, 2, None, None, None]
                          + cq_d[:, 1, None, None, None])
             + cq_d[:, 0, None, None, None])

    out = {'m': m, 'sigma': sigma, 'epsilon': epsilon,
           'm_ij': m_ij, 'm_ijk': m_ijk,
           'sigma_ij': sigma_ij, 'epsilon_ij': epsilon_ij, 'eps_ij_T': eps_ij_T,
           'anij': anij, 'bnij': bnij, 'cnijk': cnijk,
           # dispersive quadratic forms: mix1 = x^T A1 x, mix2 = x^T A2 x
           'A1': m[:, None]*m[None, :]*eps_disp_T*sigma_ij**3,
           'A2': m[:, None]*m[None, :]*eps_disp_T**2*sigma_ij**3,
           # a,b coefficients of the I1/I2 series, on device
           'a': a.to(device=device),
           'b': b.to(device=device)}

    if q2 is not None:
        q2 = q2.to(device=device)
        eps_T = epsilon/T
        u = eps_T*sigma**5*q2                       # per-component factor
        Q2 = u[:, None]*u[None, :]*sigma_ij**(-7)
        Q3 = (u[:, None, None]*u[None, :, None]*u[None, None, :]
              * sigma_ij[:, :, None]**(-3)
              * sigma_ij[:, None, :]**(-3)
              * sigma_ij[None, :, :]**(-3))
        # fold every constant into the eta-series coefficients: the whole
        # quadrupolar term collapses to two polynomial contractions
        out['AB2'] = (anij+bnij*eps_ij_T)*Q2          # (5, Nc, Nc)
        out['C3'] = cnijk*Q3                          # (5, Nc, Nc, Nc)
        out['q2'] = q2

    return out


def horner(coeffs, x):
    """sum_i coeffs[i] * x**i, evaluated without pow()."""
    out = coeffs[-1]*x+coeffs[-2]
    for i in range(len(coeffs)-3, -1, -1):
        out = out*x+coeffs[i]
    return out


class pcsaft():

    def __init__(self, parameters, temperature, device=None):

        self.parameters = parameters
        self.m = parameters['m']
        self.sigma = parameters['sigma']
        self.epsilon = parameters['epsilon']
        self.q = normalize_q(parameters.get('q', None))
        self.T = temperature
        self.Nc = len(self.m)
        self.device = device

        self.d = self.sigma*(1.0-0.12*(-3.0*self.epsilon/self.T).exp())
        if self.q is not None:
            self.q2 = 1e-19*self.q**2/(self.m*self.epsilon*kB*self.sigma**5)
        else:
            self.q2 = None

        self.kij = parameters.get('kij', None)
        C = mixing_tensors(self.m, self.sigma, self.epsilon, self.T, q2=self.q2, device=device,
                           kij=self.kij)
        self.C = C
        self.m_ij = C['m_ij']
        self.m_ijk = C['m_ijk']
        self.sigma_ij = C['sigma_ij']
        self.epsilon_ij = C['epsilon_ij']
        self.anij = C['anij']
        self.bnij = C['bnij']
        self.cnijk = C['cnijk']

        self.d = self.d.to(device=device)
        self.m = C['m']
        self.sigma = C['sigma']
        self.epsilon = C['epsilon']
        self.half_d = 0.5*self.d
        self.device = self.m.device

    # -----------------------------------------------------------------
    def _prepare(self, rho, x):

        dev = self.m.device
        rho = rho.detach().to(dev).clone().requires_grad_(True)
        x = x.detach().to(dev).clone().requires_grad_(True)
        return rho, x

    # -----------------------------------------------------------------
    def helmholtz_energy(self, rho, x):
        """f = A_res/(N kB T) at rho [A^-3] and mole fractions x (shape (Nc,)),
        elementwise in rho (any shape)."""

        C = self.C
        m, d = self.m, self.d

        dev = m.device
        if rho.device != dev:
            rho = rho.to(dev)
        if x.device != dev:
            x = x.to(dev)

        m_bar = (x*m).sum()

        # Hard-Sphere Contribution
        c = (pi/6.)*rho
        xm = x*m
        zeta0 = c*xm.sum()
        zeta1 = c*(xm*d).sum()
        zeta2 = c*(xm*d**2).sum()
        zeta3 = c*(xm*d**3).sum()
        eta = torch.clone(zeta3)

        omzeta3 = 1.0-zeta3
        log_omzeta3 = omzeta3.log()
        zeta2_cu = zeta2**3
        f_hs = m_bar/zeta0*(3.*zeta1*zeta2/omzeta3
                            + zeta2_cu/(zeta3*omzeta3**2)
                            + (zeta2_cu/zeta3**2-zeta0)*log_omzeta3)

        # Hard-Chain Contribution
        # (component axis last, so that rho may have any shape)
        dz = self.half_d*zeta2[..., None]
        omz = omzeta3[..., None]
        g_hs = 1.0/omz+3.0*dz/omz**2+2.0*dz**2/omz**3
        f_hc = -(x*(m-1.0)*g_hs.log()).sum(-1)

        # Dispersive Contribution
        C1 = 1.0+m_bar*(8.0*eta-2.0*eta**2)/(1.0-eta)**4 \
            + (1.0-m_bar)*(20.0*eta-27.0*eta**2+12.0*eta**3-2.0*eta**4)/((1.0-eta)*(2.0-eta))**2
        C1 = 1.0/C1

        # I1 = sum_i (a0_i + r*a1_i + r*s*a2_i) eta^i, with r,s independent of i
        r = (m_bar-1.0)/m_bar
        s = (m_bar-2.0)/m_bar
        ac, bc = C['a'], C['b']
        I1 = horner(ac[:, 0], eta)+r*horner(ac[:, 1], eta)+r*s*horner(ac[:, 2], eta)
        I2 = horner(bc[:, 0], eta)+r*horner(bc[:, 1], eta)+r*s*horner(bc[:, 2], eta)

        mix1 = torch.einsum('i,ij,j->', x, C['A1'], x)
        mix2 = torch.einsum('i,ij,j->', x, C['A2'], x)

        f_disp = (-2.0*I1*mix1-m_bar*C1*I2*mix2)*pi*rho

        # Quadrupolar Contribution
        if self.q is None:
            f_qq = 0.0
        else:
            # eta-series coefficients contracted with x, then summed by Horner
            q2c = torch.einsum('nij,i,j->n', C['AB2'], x, x)
            q3c = torch.einsum('nijk,i,j,k->n', C['C3'], x, x, x)
            f_q2 = -horner(q2c, eta)*pi*0.5625*rho
            f_q3 = horner(q3c, eta)*pi**2*0.5625*rho**2
            f_qq = f_q2/(1.0-f_q3/f_q2)

        return f_hs+f_hc+f_disp+f_qq

    # -----------------------------------------------------------------
    def _energy_and_derivatives(self, rho, x, need_x=False):
        """One forward pass, both derivatives. The original code evaluated
        helmholtz_energy up to three times per Newton step."""
        rho, x = self._prepare(rho, x)
        f_res = self.helmholtz_energy(rho, x)
        if need_x:
            df_drho, df_dx = torch.autograd.grad(f_res, (rho, x), create_graph=True)
        else:
            # f_res is elementwise in rho: the gradient of the sum is df/drho
            # at each density (pressure and Z then work for a vector of rho)
            df_drho = torch.autograd.grad(f_res.sum(), rho, create_graph=True)[0]
            df_dx = None
        return f_res, df_drho, df_dx

    def compressibility_factor(self, rho, x):
        _, df_drho, _ = self._energy_and_derivatives(rho, x)
        return 1.0+rho.detach().to(self.m.device)*df_drho

    def pressure(self, rho, x):
        Z = self.compressibility_factor(rho, x)
        rho = rho.detach().to(self.m.device)
        P = Z*kB*self.T*rho*1e30  # Pa
        return P.detach()

    def chemical_potential(self, rho, x):
        rho_d = rho.detach().to(self.m.device)
        x_d = x.detach().to(self.m.device)
        f_res, df_drho, df_dx = self._energy_and_derivatives(rho, x, need_x=True)
        Z = 1.0+rho_d*df_drho
        mu_res = f_res+(Z-1.0)+df_dx-(x_d*df_dx).sum()
        return mu_res.detach()

    def fugacity_coefficient(self, rho, x):
        rho_d = rho.detach().to(self.m.device)
        x_d = x.detach().to(self.m.device)
        f_res, df_drho, df_dx = self._energy_and_derivatives(rho, x, need_x=True)
        Z = 1.0+rho_d*df_drho
        mu_res = f_res+(Z-1.0)+df_dx-(x_d*df_dx).sum()
        return torch.exp(mu_res.detach())/Z.detach()

    # -----------------------------------------------------------------
    def residue(self, rho, x, Psys):
        Z = self.compressibility_factor(rho, x)
        return (Z*kB*self.T*rho-Psys)/Psys

    def diff_residue(self, rho, x, Psys):
        return torch.autograd.grad(self.residue(rho, x, Psys), rho)[0]

    def _residue_and_diff(self, rho, x, Psys):
        """res and dres/drho from a single forward pass."""
        rho, x = self._prepare(rho, x)
        f_res = self.helmholtz_energy(rho, x)
        df_drho = torch.autograd.grad(f_res, rho, create_graph=True)[0]
        Z = 1.0+rho*df_drho
        res = (Z*kB*self.T*rho-Psys)/Psys
        dres = torch.autograd.grad(res, rho)[0]
        return res.detach(), dres.detach()

    def density(self, P, x, phase, tol=1e-10, max_it=1000):

        dev = self.m.device
        x = torch.as_tensor(x).detach().to(dev)

        if phase == 'vap':
            eta = 1e-10
            rho0 = eta/((pi/6.)*(x*self.m*self.d**3).sum())
        elif phase == 'liq':
            eta = 0.5
            rho0 = eta/((pi/6.)*(x*self.m*self.d**3).sum())
        else:
            rho0 = torch.as_tensor(phase).detach().to(dev)

        rho0 = torch.clone(rho0.detach())
        Psys = torch.as_tensor(P).detach().to(dev)*1e-30
        for _ in range(max_it):
            res, dres = self._residue_and_diff(rho0, x, Psys)
            rho0 = torch.clone(rho0-res/dres)
            if abs(res) < tol:
                break

        return rho0

    def vapor_pressure(self, P0=None, tol=1e-10, max_it=1000):
        """Saturation pressure [Pa] as tensor([Psat]).

        Pure fluid: from coexistence(), no initial guess needed (P0 is
        ignored). More than one component: the original successive
        substitution on phi_L/phi_V at x = 1/Nc, from P0 [Pa].
        """
        if self.Nc == 1:
            return torch.tensor([self.coexistence()[2]])
        if P0 is None:
            raise ValueError('P0 is needed for more than one component')

        x = torch.ones(self.Nc, device=self.m.device)/self.Nc
        P0 = torch.as_tensor(P0).detach().to(self.m.device)

        for _ in range(max_it):
            rhoV = self.density(P0, x, 'vap')
            rhoL = self.density(P0, x, 'liq')
            phiV = self.fugacity_coefficient(rhoV, x)
            phiL = self.fugacity_coefficient(rhoL, x)

            res = abs(phiL/phiV-1.0)
            P0 = torch.clone(P0*phiL/phiV)
            if res < tol:
                break

        return P0
    # =================================================================
    # Pure fluid (Nc = 1): branches of P(rho), coexistence, energies.
    # Internally these routines work with p = P/(kB T) in A^-3 and rho in
    # A^-3, as lj_eos; all derivatives in rho by autograd on
    # helmholtz_energy, which is elementwise in rho:
    #   p   = rho + rho^2 f'
    #   p'  = 1 + 2 rho f' + rho^2 f''
    #   p'' = 2 f' + 4 rho f'' + rho^2 f'''
    # =================================================================
    def _x_pure(self):
        if self.Nc != 1:
            raise NotImplementedError('pure-fluid method, but the parameters have %d components' % self.Nc)
        return torch.ones(1, device=self.m.device)

    @property
    def _rho_per_eta(self):
        """rho [A^-3] per unit of packing fraction (pure fluid)."""
        return 1.0/float((pi/6.)*(self.m*self.d**3).sum())

    @property
    def _rho_max(self):
        return ETA_MAX*self._rho_per_eta

    def _f_derivatives(self, rho, order):
        """[f, f', ..., f^(order)] (d/drho) at rho [A^-3], elementwise, detached."""
        x1 = self._x_pure()
        r = torch.as_tensor(rho, dtype=torch.float64).detach().to(self.m.device).clone().requires_grad_()
        with torch.enable_grad():
            out = [self.helmholtz_energy(r, x1)]
            for k in range(order):
                out.append(torch.autograd.grad(out[-1].sum(), r, create_graph=k+1 < order)[0])
        return [o.detach() for o in out]

    def _p_derivatives(self, rho, order):
        """[p, dp/drho, ..., d^order p/drho^order] at rho [A^-3], elementwise (order <= 2)."""
        r = torch.as_tensor(rho, dtype=torch.float64).detach().to(self.m.device)
        f = self._f_derivatives(r, order+1)
        out = [r+r*r*f[1]]
        if order >= 1:
            out.append(1.0+2.0*r*f[1]+r*r*f[2])
        if order >= 2:
            out.append(2.0*f[1]+4.0*r*f[2]+r*r*f[3])
        return out

    def _p(self, rho):
        """p = P/kT [A^-3] at a scalar rho [A^-3], as a float."""
        return float(self._p_derivatives(torch.tensor([float(rho)]), 0)[0])

    def _dp(self, rho):
        return float(self._p_derivatives(torch.tensor([float(rho)]), 1)[1])

    def _beta_mu(self, rho):
        """beta mu = ln rho + mu_res/kT (without ln Lambda^3), elementwise:
        for a pure fluid mu_res/kT = f + rho f'."""
        r = torch.as_tensor(rho, dtype=torch.float64).detach().to(self.m.device)
        f, df = self._f_derivatives(r, 1)
        return torch.log(r)+f+r*df

    def _dp_roots(self):
        """Roots of dp/drho in (0, rho_max] and the sign of dp/drho after each.

        The grid is logarithmic in the packing fraction up to eta = 0.05 (the
        vapor spinodal at low T) and linear above it.
        """
        from scipy.optimize import brentq
        eta = np.concatenate([np.geomspace(1e-10, 0.05, 800, endpoint=False),
                              np.linspace(0.05, ETA_MAX, 2600)])
        g = eta*self._rho_per_eta
        dp = self._p_derivatives(torch.tensor(g), 1)[1].cpu().numpy()
        idx = np.nonzero(np.sign(dp[1:]) != np.sign(dp[:-1]))[0]
        roots = [brentq(self._dp, g[i], g[i+1], xtol=1e-15*g[i+1], rtol=1e-15) for i in idx]
        return roots, [np.sign(dp[i+1]) for i in idx]

    def _branches(self):
        """(vapor spinodal, liquid spinodal, end of the liquid branch) [A^-3].

        The vapor spinodal is the first maximum of P(rho); the liquid branch
        starts at the first minimum whose following maximum (or eta = ETA_MAX)
        lies above the vapor spinodal pressure, which skips the spurious loops
        PC-SAFT may have at high density and low T (Privat et al., Ind. Eng.
        Chem. Res. 49, 1765 (2010)). Above T_c the spinodals are None.
        """
        if getattr(self, '_branches_cache', None) is not None:    # T is fixed
            return self._branches_cache
        roots, signs = self._dp_roots()
        if not roots or signs[0] > 0:                       # supercritical
            ends = [r for r, s in zip(roots, signs) if s < 0]
            self._branches_cache = (None, None, ends[0] if ends else self._rho_max)
            return self._branches_cache
        p_v = self._p(roots[0])
        for k in range(1, len(roots), 2):                    # minima
            top = roots[k+1] if k+1 < len(roots) else self._rho_max
            if k+1 >= len(roots) or self._p(top) > p_v:
                self._branches_cache = (roots[0], roots[k], top)
                return self._branches_cache
        raise RuntimeError('PC-SAFT isotherm at T = %g K has no liquid branch' % float(self.T))

    def spinodal(self):
        """Spinodal densities (rho_v, rho_l) [A^-3]: ends of the stable vapor
        and liquid branches (dP/drho = 0). None above the critical temperature."""
        rv, rl, _ = self._branches()
        return None if rv is None else (rv, rl)

    def _density(self, p, phase, branches=None):
        """rho [A^-3] at p = P/kT [A^-3] on the 'vap' or 'liq' branch, by
        Brent between 0, the spinodals and the end of the liquid branch."""
        from scipy.optimize import brentq
        if phase not in ('vap', 'liq'):
            raise ValueError("phase must be 'vap' or 'liq'")
        rv, rl, top = self._branches() if branches is None else branches
        f = lambda r: self._p(r)-p
        # rho -> 0 would make f_hs 0/0 (zeta2^3 underflows); rho = 1e-6 p has
        # p(rho) ~ rho < p on any branch that starts at rho = 0
        tiny = 1e-6*p
        if rv is not None and phase == 'vap':
            lo, hi = tiny, rv
        else:
            lo, hi = (tiny if rv is None else rl), top
        if f(lo)*f(hi) > 0:
            raise ValueError('no %s root at P = %g Pa, T = %g K' % (phase, p*kB*float(self.T)*1e30, float(self.T)))
        return brentq(f, lo, hi, xtol=1e-300, rtol=1e-15, maxiter=500)

    def phase_density(self, P, phase):
        """Density [A^-3] of the pure fluid at pressure P [Pa] on the 'vap' or
        'liq' branch.

        Always the root of the requested branch; ValueError if that branch has
        no root at P (e.g. vapor above the spinodal pressure). Above T_c both
        phases give the same root.
        """
        return self._density(float(P)*1e-30/(kB*float(self.T)), phase)

    def _coexistence_newton(self, rv, rl, tol=1e-13, maxiter=50):
        """Newton on p(rv) = p(rl), beta mu(rv) = beta mu(rl) in (ln rv, ln rl).

        Jacobian from Gibbs-Duhem: d(beta mu)/d ln rho = dp/drho.
        """
        x = np.log([rv, rl])
        for _ in range(maxiter):
            r = torch.tensor(np.exp(x))
            p, dp = self._p_derivatives(r, 1)
            mu = self._beta_mu(r)
            res = np.array([float(p[0]-p[1]), float(mu[0]-mu[1])])
            r, dp = r.numpy(), dp.cpu().numpy()
            J = np.array([[r[0]*dp[0], -r[1]*dp[1]], [dp[0], -dp[1]]])
            dx = np.linalg.solve(J, -res)
            x = x+dx
            if np.max(np.abs(dx)) < tol:
                break
        return tuple(np.exp(x))

    def coexistence(self, guess=None):
        """Liquid-vapor coexistence of the pure fluid at this temperature:
        (rho_v, rho_l, Psat) in A^-3, A^-3 and Pa.

        No initial guess is needed: Psat is the root of mu_l(P) - mu_v(P)
        between the spinodal pressures, where it is unique, polished by a 2x2
        Newton on (rho_v, rho_l). guess = (rho_v, rho_l) [A^-3] skips the
        bracketing (continuation in T).
        """
        from scipy.optimize import brentq
        if guess is None:
            br = self._branches()
            if br[0] is None:
                raise ValueError('T = %g K is above the critical temperature' % float(self.T))
            p_hi = self._p(br[0])
            p_lo = max(self._p(br[1]), 1e-10*p_hi)

            def dmu(lnp):
                p = np.exp(lnp)
                rv = self._density(p, 'vap', br)
                rl = self._density(p, 'liq', br)
                return float(self._beta_mu(torch.tensor([rl]))-self._beta_mu(torch.tensor([rv])))

            lnp = brentq(dmu, np.log(p_lo)+1e-13, np.log(p_hi)-1e-13, xtol=1e-15, rtol=1e-15)
            p = np.exp(lnp)
            guess = (self._density(p, 'vap', br), self._density(p, 'liq', br))
        rv, rl = self._coexistence_newton(*guess)
        # Psat from the vapor: at low T the liquid Z = 1 + rho f' ~ 1e-8 is a
        # cancellation of O(1) terms and p(rl) has only ~6 exact digits
        Psat = self._p(rv)*kB*float(self.T)*1e30
        return rv, rl, Psat

    def internal_energy(self, rho):
        """Residual internal energy U_res/(N kB T) = -T df/dT of the pure
        fluid at rho [A^-3], elementwise (U_res per molecule in J is
        internal_energy*kB*T).

        df/dT by forward-mode autograd: T enters through d(T) and eps/T.
        """
        import torch.autograd.forward_ad as fwAD
        x1 = self._x_pure()
        rho = torch.as_tensor(rho, dtype=torch.float64).detach().to(self.m.device)
        T0 = float(self.T)
        with fwAD.dual_level():
            T = fwAD.make_dual(torch.tensor(T0), torch.tensor(1.0))
            f = pcsaft(self.parameters, T, device=self.device).helmholtz_energy(rho, x1)
            dfdT = fwAD.unpack_dual(f).tangent
        return -T0*dfdT


# ---------------------------------------------------------------------------
# Functions over temperature for a pure fluid, in the cdft units:
# parameters = {'m': tensor([m]), 'sigma': tensor([A]), 'epsilon':
# tensor([eps/kB in K])}, T in K, rho in A^-3 (molecules), P in Pa.
# ---------------------------------------------------------------------------

def _critical_search(parameters, eta_max=0.4):
    """(T, rho) [K, A^-3] near the critical point: T where the minimum of
    dp/drho over 0 < eta < eta_max (away from any spurious loop at high
    density) crosses zero, and the density of that minimum."""
    from scipy.optimize import brentq, minimize_scalar
    eps = float(parameters['epsilon'][0])
    eta = np.linspace(1e-3, eta_max, 400)

    def min_dp(T):
        eos = pcsaft(parameters, T)
        r = eta*eos._rho_per_eta
        dp = eos._p_derivatives(torch.tensor(r), 1)[1].cpu().numpy()
        i = int(np.clip(np.argmin(dp), 1, len(r)-2))
        res = minimize_scalar(eos._dp, bounds=(r[i-1], r[i+1]), method='bounded',
                              options={'xatol': 1e-12*r[i]})
        return res.fun, res.x

    T_lo = eps
    while min_dp(T_lo)[0] >= 0:
        T_lo *= 0.8
    T_hi = 1.25*T_lo
    while min_dp(T_hi)[0] < 0:
        T_lo, T_hi = T_hi, 1.25*T_hi
    Tc = brentq(lambda T: min_dp(T)[0], T_lo, T_hi, xtol=1e-10*T_hi)
    return Tc, min_dp(Tc)[1]


def critical_point(parameters, guess=None):
    """Critical point of a pure fluid, dP/drho = d2P/drho2 = 0:
    (Tc [K], rho_c [A^-3], Pc [Pa]).

    No guess is needed (the critical temperature is bracketed from eps/kB);
    guess = (Tc [K], rho_c [A^-3]) skips that search.
    """
    from scipy.optimize import fsolve
    eps = float(parameters['epsilon'][0])
    if guess is None:
        guess = _critical_search(parameters)
    rpe = pcsaft(parameters, guess[0])._rho_per_eta

    def eqs(x):                         # in kT/eps and eta, for a well scaled system
        eos = pcsaft(parameters, x[0]*eps)
        _, dp, d2p = eos._p_derivatives(torch.tensor([x[1]*eos._rho_per_eta]), 2)
        return [float(dp), float(d2p)*eos._rho_per_eta]

    Ts, es = fsolve(eqs, [guess[0]/eps, guess[1]/rpe], xtol=1e-12)
    Tc = float(Ts)*eps
    eos = pcsaft(parameters, Tc)
    rc = float(es)*eos._rho_per_eta
    return Tc, rc, eos._p(rc)*kB*Tc*1e30


def vle_curve(parameters, Tmin, n=100, dT_min=1e-6):
    """Liquid-vapor coexistence curve of a pure fluid from Tmin [K] up to the
    critical point.

    n temperatures, denser near T_c (T = T_c - (T_c - T_min) s^2), the last
    one at T_c (1 - dT_min); each starts from the previous one, extrapolated
    with the (classical) square-root law of the EOS.

    Returns a dict with arrays T [K], rho_v, rho_l [A^-3] and P [Pa] (the
    critical point appended as the last entry) and the scalars Tc, rhoc, Pc.
    """
    Tc, rhoc, Pc = critical_point(parameters)
    s = np.linspace(1.0, np.sqrt(dT_min*Tc/(Tc-Tmin)), n)
    T = Tc-(Tc-Tmin)*s**2
    rho_v, rho_l, P = np.empty(n), np.empty(n), np.empty(n)
    guess = None
    for k, Tk in enumerate(T):
        eos = pcsaft(parameters, Tk)
        try:
            rho_v[k], rho_l[k], P[k] = eos.coexistence(guess)
        except (ValueError, np.linalg.LinAlgError):
            rho_v[k], rho_l[k], P[k] = eos.coexistence()
        if not (rho_v[k] < rhoc < rho_l[k]):     # Newton fell on the trivial solution
            rho_v[k], rho_l[k], P[k] = eos.coexistence()
        if k+1 < n:
            f = np.sqrt((Tc-T[k+1])/(Tc-Tk))
            guess = (rhoc-(rhoc-rho_v[k])*f, rhoc+(rho_l[k]-rhoc)*f)
    return {'T': np.append(T, Tc), 'rho_v': np.append(rho_v, rhoc),
            'rho_l': np.append(rho_l, rhoc), 'P': np.append(P, Pc),
            'Tc': Tc, 'rhoc': rhoc, 'Pc': Pc}


# ---------------------------------------------------------------------------
# Binary mixtures: isothermal P-x-y phase envelope.
# ---------------------------------------------------------------------------

def _pure(parameters, i):
    """Parameters of component i alone."""
    return {k: v[i:i+1] for k, v in parameters.items() if k in ('m', 'sigma', 'epsilon', 'q')}


class _BinaryVLE:
    """Equilibrium equations of a binary at fixed T in the variables

        w = (a, d, s, t):  rho_l = exp(a+d), rho_v = exp(a-d),
                           x_l = s+t,       x_v = s-t      (mole fractions of component L),

    p_l = p_v and ln f_i^l = ln f_i^v (ln f_i = ln(rho x_i) + mu_res_i/kT). At the
    critical point d = t = 0, and the envelope continues through it with the
    labels swapped, so a continuation in w crosses it smoothly.
    """

    def __init__(self, eos, L):
        self.eos, self.L = eos, L

    def x_vector(self, xL):
        return torch.stack([xL, 1.0-xL]) if self.L == 0 else torch.stack([1.0-xL, xL])

    def mu_p(self, rho, x):
        """(mu_res/kT per component, p = P/kT), keeping the graph in rho and x."""
        f = self.eos.helmholtz_energy(rho, x)
        df_drho, df_dx = torch.autograd.grad(f, (rho, x), create_graph=True)
        Z = 1.0+rho*df_drho
        return f+(Z-1.0)+df_dx-(x*df_dx).sum(), rho*Z

    def residuals(self, w, p_ref):
        a, d, s, t = w
        rl, rv = torch.exp(a+d), torch.exp(a-d)
        xl, xv = self.x_vector(s+t), self.x_vector(s-t)
        mul, pl = self.mu_p(rl, xl)
        muv, pv = self.mu_p(rv, xv)
        lnf = torch.log(xl)+torch.log(rl)+mul-torch.log(xv)-torch.log(rv)-muv
        return torch.cat([((pl-pv)/p_ref)[None], lnf]), pv

    def res_jac(self, w, p_ref):
        w = w.detach().clone().requires_grad_()
        with torch.enable_grad():
            r, pv = self.residuals(w, p_ref)
            J = torch.stack([torch.autograd.grad(r[k], w, retain_graph=k < 2)[0] for k in range(3)])
        return r.detach(), J.detach(), float(pv.detach())

    def newton(self, w, k, value, p_ref, tol=1e-11, maxit=25):
        """Solve the 3 equations plus w[k] = value; (w, iterations, p_v) or None."""
        e = torch.zeros(4)
        e[k] = 1.0
        for it in range(maxit):
            r, J, pv = self.res_jac(w, p_ref)
            if not (torch.isfinite(r).all() and torch.isfinite(J).all()):
                return None
            dw = torch.linalg.solve(torch.vstack([J, e]), torch.cat([-r, (value-w[k])[None]]))
            w = w+dw
            xl, xv = float(w[2]+w[3]), float(w[2]-w[3])
            if not (0.0 < xl < 1.0 and 0.0 < xv < 1.0):
                return None
            if float(dw.abs().max()) < tol:
                r, _, pv = self.res_jac(w, p_ref)
                return (w, it+1, pv) if float(r.abs().max()) < 1e-8 else None
        return None

    def tangent(self, w, k, p_ref):
        _, J, _ = self.res_jac(w, p_ref)
        e = torch.zeros(4)
        e[k] = 1.0
        t = torch.linalg.solve(torch.vstack([J, e]), torch.tensor([0.0, 0.0, 0.0, 1.0]))
        return t/t.norm()


def pxy_isotherm(parameters, T, x_start=1e-5, h0=0.01, h_max=0.015, d_critical=0.02, max_points=5000):
    """Isothermal vapor-liquid envelope of a binary mixture, P-x-y.

    parameters: PC-SAFT parameters of the two components ({'m', 'sigma',
    'epsilon'} tensors of length 2, optionally 'kij' as a 2x2 tensor).

    The curve starts at the saturated pure component with the higher critical
    temperature (which must be subcritical at T) and is followed by arc-length
    continuation (Newton on the equilibrium equations plus one specified
    variable, the one that changes fastest along the curve; h_max is the
    largest arc-length step in (ln rho, x) units). It ends either at the other
    pure component, if that one is also subcritical, or close to the mixture
    critical point: there the two phases become identical, the equations
    degenerate, and the continuation stops once ln(rho_l/rho_v) < 2 d_critical.
    The critical point is then extrapolated from the last points, using that x,
    P and ln rho are even functions of d = ln(rho_l/rho_v)/2 along the envelope.

    Returns a dict with arrays (one entry per point, pure-component end points
    included) x and y [mole fractions of each component, shape (n, 2)], P [Pa],
    rho_l, rho_v [A^-3], and 'critical': {'x', 'P', 'rho'} or None.
    """
    if len(parameters['m']) != 2:
        raise ValueError('pxy_isotherm needs exactly two components')
    T = float(T)
    Tc = [critical_point(_pure(parameters, i))[0] for i in range(2)]
    H = int(np.argmax(Tc))
    L = 1-H
    if T >= Tc[H]:
        raise ValueError('T = %g K is above the critical temperature of both components' % T)

    eos = pcsaft(parameters, T)
    vle = _BinaryVLE(eos, L)
    kT = kB*T*1e30                                       # p [A^-3] -> P [Pa]

    # start: pure H at saturation, then a trace of L in it
    rv0, rl0, P0 = pcsaft(_pure(parameters, H), T).coexistence()
    xH = torch.zeros(2)
    xH[H] = 1.0
    with torch.enable_grad():
        mu = [vle.mu_p(torch.tensor(r).requires_grad_(), xH.clone().requires_grad_())[0][L].detach()
              for r in (rl0, rv0)]
    K = float(torch.exp(mu[0]-mu[1]))*rl0/rv0            # K of L at infinite dilution
    xl, xv = x_start, min(K*x_start, 0.5)
    w = torch.tensor([0.5*np.log(rl0*rv0), 0.5*np.log(rl0/rv0), 0.5*(xl+xv), 0.5*(xl-xv)])
    p_ref = P0/kT
    sol = vle.newton(w, 2, w[2], p_ref)
    if sol is None:
        raise RuntimeError('no equilibrium solution next to pure component %d at T = %g K' % (H, T))
    w, _, pv = sol

    pts = [w]
    Ps = [pv*kT]
    t_prev = None
    k = 2
    h = h0
    near_critical = False
    while len(pts) < max_points:
        p_ref = Ps[-1]/kT
        t = vle.tangent(w, k, p_ref)
        if t_prev is None:
            t = t if t[2] > 0 else -t                    # x of L increasing
        elif float(t @ t_prev) < 0:
            t = -t
        k = int(t.abs().argmax())
        sol = vle.newton(w+h*t, k, (w+h*t)[k], p_ref)
        if sol is not None and float(sol[0][1])*float(w[1]) <= 0.0:
            sol = None                                   # stepped across the critical point
        if sol is None:
            h *= 0.5
            if h < 1e-6:
                if abs(float(w[1])) < 0.1:               # Jacobian singular next to the critical point
                    near_critical = True
                    break
                raise RuntimeError('continuation stalled at x = %g, P = %g Pa' % (float(w[2]+w[3]), Ps[-1]))
            continue
        w_new, its, pv = sol
        pts.append(w_new)
        Ps.append(pv*kT)
        w, t_prev = w_new, t
        if abs(float(w[1])) < d_critical:
            near_critical = True
            break
        if float(w[2]+w[3]) > 1.0-1e-4 and float(w[2]-w[3]) > 1.0-1e-4:
            break                                        # reached pure L (subcritical)
        # near the critical point keep |step in d| below |d|/2
        h_cap = h_max if abs(float(t[1])) < 1e-12 else min(h_max, 0.5*abs(float(w[1]))/abs(float(t[1])))
        h = min(h*(1.5 if its <= 3 else (0.7 if its > 6 else 1.0)), h_cap)

    critical = None
    if near_critical:
        # a, s and P are even in d along the envelope (swapping the phase
        # labels maps d -> -d): fit them in d^2 over the last points, at d = 0
        W = torch.stack(pts).numpy()
        sel = np.nonzero(np.abs(W[:, 1]) < 10*max(abs(W[-1, 1]), d_critical))[0][-8:]
        d2 = W[sel, 1]**2
        deg = 2 if len(sel) >= 5 else 1
        fit = lambda y: float(np.polyval(np.polyfit(d2, y, deg), 0.0))
        critical = {'x': fit(W[sel, 2]), 'P': fit(np.array(Ps)[sel]), 'rho': float(np.exp(fit(W[sel, 0])))}

    W = torch.stack(pts).numpy()
    xl = np.concatenate([[0.0], W[:, 2]+W[:, 3]])
    xv = np.concatenate([[0.0], W[:, 2]-W[:, 3]])
    rho_l = np.concatenate([[rl0], np.exp(W[:, 0]+W[:, 1])])
    rho_v = np.concatenate([[rv0], np.exp(W[:, 0]-W[:, 1])])
    P = np.concatenate([[P0], Ps])
    if critical is None and xl[-1] > 1.0-1e-3:          # close on pure L
        rvL, rlL, PL = pcsaft(_pure(parameters, L), T).coexistence()
        xl, xv = np.append(xl, 1.0), np.append(xv, 1.0)
        rho_l, rho_v, P = np.append(rho_l, rlL), np.append(rho_v, rvL), np.append(P, PL)

    def both(xL):
        out = np.empty((len(xL), 2))
        out[:, L], out[:, H] = xL, 1.0-xL
        return out

    if critical is not None:
        xc = np.empty(2)
        xc[L], xc[H] = critical['x'], 1.0-critical['x']
        critical['x'] = xc
    return {'x': both(xl), 'y': both(xv), 'P': P, 'rho_l': rho_l, 'rho_v': rho_v,
            'critical': critical}
