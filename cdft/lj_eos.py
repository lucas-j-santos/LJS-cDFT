import numpy as np
import torch

torch.set_default_dtype(torch.float64)

pi = np.pi
kB = 1.380649e-23
NA = 6.02214076e23

# Johnson, Zollweg & Gubbins, Molec. Phys. 78, 591 (1993)

xlj = torch.tensor([0.8623085097507421,2.976218765822098,-8.402230115796038,0.1054136629203555,
              -0.8564583828174598,1.582759470107601,0.7639421948305453,1.753173414312048,
              2.798291772190376e3,-4.8394220260857657e-2,0.9963265197721935,-3.698000291272493e1,
              2.084012299434647e1,8.305402124717285e1,-9.574799715203068e2,-1.477746229234994e2,
              6.398607852471505e1,1.603993673294834e1,6.805916615864377e1,-2.791293578795945e3,
              -6.245128304568454,-8.116836104958410e3,1.488735559561229e1,-1.059346754655084e4,
              -1.131607632802822e2,-8.867771540418822e3,-3.986982844450543e1,-4.689270299917261e3,
              2.593535277438717e2,-2.694523589434903e3,-7.218487631550215e2,1.721802063863269e2])

GAMMA = 3.0
RHOSTAR_MAX = 1.2       # upper end of the MBWR fit (rho sigma^3)


def acoef(Tstar):
    # torch.sqrt instead of np.sqrt: also works for a tensor T* (d/dT by autograd)
    Tstar = torch.as_tensor(Tstar, dtype=torch.float64)
    a = torch.stack([xlj[0]*Tstar+xlj[1]*torch.sqrt(Tstar)+xlj[2]+xlj[3]/Tstar+xlj[4]/Tstar**2,
                xlj[5]*Tstar+xlj[6]+xlj[7]/Tstar+xlj[8]/Tstar**2, xlj[9]*Tstar+xlj[10]+xlj[11]/Tstar,
                xlj[12]+0*Tstar, xlj[13]/Tstar+xlj[14]/Tstar**2, xlj[15]/Tstar, xlj[16]/Tstar+xlj[17]/Tstar**2,
                xlj[18]/Tstar**2])
    return a


def bcoef(Tstar):
    Tstar = torch.as_tensor(Tstar, dtype=torch.float64)
    b = torch.stack([xlj[19]/Tstar**2+xlj[20]/Tstar**3, xlj[21]/Tstar**2+xlj[22]/Tstar**4,
                xlj[23]/Tstar**2+xlj[24]/Tstar**3, xlj[25]/Tstar**2+xlj[26]/Tstar**4,
                xlj[27]/Tstar**2+xlj[28]/Tstar**3, xlj[29]/Tstar**2+xlj[30]/Tstar**3+xlj[31]/Tstar**4])
    return b


# The exponential part of the MBWR, sum_i b_i G_i(rho*), with the recursion
#   G_1 = (1-F)/(2 gamma),  G_{i+1} = -(F rho*^(2i) - 2i G_i)/(2 gamma),
# F = exp(-gamma rho*^2), unrolled once into
#   G_i = alpha_i (1-F) - F sum_k beta_ik rho*^(2k).
_alpha = np.zeros(6)
_beta = np.zeros((6, 7))
_alpha[0] = 0.5/GAMMA
for _i in range(1, 6):
    _alpha[_i] = (_i/GAMMA)*_alpha[_i-1]
    _beta[_i] = (_i/GAMMA)*_beta[_i-1]
    _beta[_i, _i] = 0.5/GAMMA
_alpha = torch.tensor(_alpha)
_betaT = torch.tensor(_beta.T.copy())


def mbwr_coefficients(Tstar, sigma):
    """Coefficients of the three quantities of the MBWR that share one form,

        X(rho) = sum_{i=1..8} p_i rho^i - q_0 (F-1) - F sum_{k=1..6} q_k rho^(2k),
        F = exp(-gamma sigma^6 rho^2),

    with rho in A^-3 (sigma^(3i) and 1/T* already folded in):

      'f'  : A_res/(N kB T)                  p_i = a_i/i,       q_0 = sum b alpha, q_k = sum b beta
      'mu' : mu_ex/kB T = f + rho f'         p_i = a_i (1+1/i), q_0 = same,        q_k = sum b beta - b_k
      'z'  : Z - 1 = rho f' = mu_ex/kT - f   p_i = a_i,         q_0 = 0,           q_k = -b_k

    ('z' is the MBWR pressure itself: P* = rho* T* + sum a_i rho*^(i+1) + F sum b_k rho*^(2k+1).)

    Returns {name: (p list, q list)}; the entries are 0-d tensors (or tensors
    of T*'s shape), differentiable if T* is a tensor that requires grad.
    """
    Ts = torch.as_tensor(Tstar, dtype=torch.float64)
    a = acoef(Ts)
    b = bcoef(Ts)
    s3 = float(sigma)**3
    i = torch.arange(1.0, 9.0).reshape((8,)+(1,)*Ts.dim())
    k = torch.arange(1.0, 7.0).reshape((6,)+(1,)*Ts.dim())
    q0 = torch.tensordot(_alpha, b, dims=1)
    qk = torch.tensordot(_betaT, b, dims=1)[1:]          # k = 1..6
    sp, sq = s3**i/Ts, s3**(2*k)/Ts                       # unit folding
    zero = torch.zeros_like(q0)
    out = {'f': (a/i*sp, torch.cat([(q0/Ts)[None], qk*sq])),
           'mu': (a*(1+1/i)*sp, torch.cat([(q0/Ts)[None], (qk-b)*sq])),
           'z': (a*sp, torch.cat([zero[None], -b*sq]))}
    return {n: (list(p), list(q)) for n, (p, q) in out.items()}


class _HelmholtzEnergy(torch.autograd.Function):
    """f(rho) of the MBWR with the closed-form derivative df/drho = (Z-1)/rho.

    Forward runs in place and backward saves only rho, instead of the ~30
    intermediates autograd would keep. Backward is itself differentiable
    (create_graph=True) through the closed form of Z-1.
    """

    @staticmethod
    def forward(ctx, rho, eos):
        ctx.save_for_backward(rho)
        ctx.eos = eos
        return eos._mbwr(rho.detach(), 'f', True)

    @staticmethod
    def backward(ctx, grad):
        rho, = ctx.saved_tensors
        eos = ctx.eos
        graph = torch.is_grad_enabled()
        dfdrho = eos._mbwr(rho, 'z', not graph, over_rho=True)     # (Z-1)/rho
        return grad*dfdrho, None


class lj_eos():

    def __init__(self, parameters, temperature, device=None):
        # device is kept for compatibility: the coefficients are python
        # floats, so the same object works on any device

        self.parameters = parameters
        self.sigma = self.parameters['sigma']
        self.epsilon = self.parameters['epsilon']
        self.T = temperature
        self.Tstar = self.T/self.epsilon # 0.7 <= T* <= 6
        self.d = self.sigma*(1+0.2977*self.Tstar)/(1+0.33163*self.Tstar+1.0477e-3*self.Tstar**2)

        self._s3 = float(self.sigma)**3
        self._kT = kB*float(self.T)                      # J
        self._g = GAMMA*self._s3**2                      # F = exp(-g rho^2), rho in A^-3
        self._rho_max = RHOSTAR_MAX/self._s3
        co = mbwr_coefficients(float(self.Tstar), self.sigma)
        self._co = {n: ([float(x) for x in p], [float(x) for x in q]) for n, (p, q) in co.items()}
        self._const_cache = {}

    # --------------------------------------------------------------- MBWR
    def _const(self, name, device):
        """The coefficients of _co[name] as 0-d tensors on device (cached)."""
        key = (name, str(device))
        if key not in self._const_cache:
            p, q = self._co[name]
            self._const_cache[key] = ([torch.tensor(c, device=device) for c in p],
                                      [torch.tensor(c, device=device) for c in q])
        return self._const_cache[key]

    def _mbwr(self, rho, name, inplace, coeffs=None, over_rho=False):
        """sum p_i rho^i - q_0 (F-1) - F sum q_k rho^(2k), elementwise, for the
        coefficient set name ('f', 'mu' or 'z') or the given coeffs.

        Horner with one fused addcmul per degree and F-1 by expm1 (no
        cancellation at low density). inplace=True reuses the temporaries
        (about 20 passes over the grid in all) and must not be used under
        autograd. over_rho=True returns the same divided by rho (exact at
        rho = 0; needs q_0 = 0, as for 'z').
        """
        if coeffs is None:
            (p, q), (pt, qt) = self._co[name], self._const(name, rho.device)
        else:
            p, q = coeffs
            pt, qt = p, q
        rho_sq = rho*rho
        Fm1 = torch.expm1(rho_sq*(-self._g))
        if inplace:
            out = torch.mul(rho, p[7]).add_(p[6])
            for c in pt[5::-1]:
                torch.addcmul(c, out, rho, out=out)
            h = torch.mul(rho_sq, q[6]).add_(q[5])
            for c in qt[4:0:-1]:
                torch.addcmul(c, h, rho_sq, out=h)
            if over_rho:
                h.mul_(rho)
            else:
                out.mul_(rho)
                h.mul_(rho_sq)
            out.sub_(h)                     # -F h = -h - h (F-1)
            return out.addcmul_(h.add_(q[0]), Fm1, value=-1.0)
        out = rho*p[7]+p[6]
        for c in pt[5::-1]:
            out = torch.addcmul(c, out, rho)
        h = rho_sq*q[6]+q[5]
        for c in qt[4:0:-1]:
            h = torch.addcmul(c, h, rho_sq)
        if over_rho:
            h = h*rho
        else:
            out = out*rho
            h = h*rho_sq
        return out-h-(h+q[0])*Fm1

    @staticmethod
    def _inplace_ok(rho):
        return not (torch.is_grad_enabled() and rho.requires_grad)

    def helmholtz_energy(self, rho):
        """f = A_res/(N kB T) at rho [A^-3], elementwise.

        Differentiable by autograd (any order), with the closed-form
        df/drho = (Z-1)/rho in the backward pass.
        """
        if self._inplace_ok(rho):
            return self._mbwr(rho, 'f', True)
        return _HelmholtzEnergy.apply(rho, self)

    def chemical_potential_analytic(self, rho):
        """mu_ex/kT = f + rho*df/drho in closed form, elementwise.

        No graph: meant for the DFT hot loop (one expm1 and ~30 elementwise
        operations, done in place). Use helmholtz_energy for derivatives.
        """
        return self._mbwr(rho, 'mu', True)

    def chemical_potential(self, rho):
        """mu_ex/kT at rho [A^-3] (same as chemical_potential_analytic)."""
        return self.chemical_potential_analytic(torch.as_tensor(rho).detach())

    def compressibility_factor(self, rho):
        """Z = P/(rho kB T) = 1 + rho df/drho, in closed form."""
        rho = torch.as_tensor(rho).detach()
        return self._mbwr(rho, 'z', True).add_(1.0)

    def pressure(self, rho):
        """P [Pa] at rho [A^-3], elementwise."""
        rho = torch.as_tensor(rho).detach()
        return self.compressibility_factor(rho).mul_(rho).mul_(self._kT*1e30)

    def fugacity_coefficient(self, rho):

        return torch.exp(self.chemical_potential(rho))/self.compressibility_factor(rho)

    def internal_energy(self, rho):
        """Residual internal energy U_res/(N kB T) = -T* df/dT* at rho [A^-3],
        elementwise (U_res/(N eps) = internal_energy*T/epsilon).

        df/dT* by autograd through the MBWR coefficients.
        """
        rho = torch.as_tensor(rho, dtype=torch.float64).detach()
        Ts = float(self.Tstar)
        with torch.enable_grad():
            T = torch.full(rho.shape, Ts, requires_grad=True)
            f = self._mbwr(rho, None, False, coeffs=mbwr_coefficients(T, self.sigma)['f'])
            dfdT = torch.autograd.grad(f.sum(), T)[0]
        return -Ts*dfdT

    # ------------------------------------- P/kT and its derivatives in rho
    # Internally the equilibrium routines work with p = P/(kB T) in A^-3.

    def _p(self, rho):
        """p = P/kT [A^-3] at a scalar rho [A^-3], as a float."""
        r = torch.tensor([float(rho)])
        return float(r*self.compressibility_factor(r))

    def _p_derivatives(self, rho, order):
        """[p, dp/drho, ..., d^order p/drho^order] at rho [A^-3], elementwise.

        p = rho (1 + z) with z = Z-1, so p' = 1 + z + rho z' and
        p'' = 2 z' + rho z''; z', z'' by autograd on the closed form of z.
        """
        x = torch.as_tensor(rho, dtype=torch.float64).detach().clone().requires_grad_()
        with torch.enable_grad():
            z = [self._mbwr(x, 'z', False)]
            for k in range(order):
                z.append(torch.autograd.grad(z[-1].sum(), x, create_graph=k+1 < order)[0])
        x = x.detach()
        out = [x*(1.0+z[0].detach())]
        if order >= 1:
            out.append(1.0+z[0].detach()+x*z[1].detach())
        if order >= 2:
            out.append(2.0*z[1].detach()+x*z[2].detach())
        return out

    def _dp(self, rho):
        return float(self._p_derivatives(torch.tensor([float(rho)]), 1)[1])

    # -------------------------------------------- liquid-vapor equilibrium
    def _dp_roots(self, npts=2000):
        """Roots of dp/drho in (0, rho_max] and the sign of dp/drho after each."""
        from scipy.optimize import brentq
        grid = torch.linspace(1e-6*self._rho_max, self._rho_max, npts)
        dp = self._p_derivatives(grid, 1)[1].numpy()
        g = grid.numpy()
        idx = np.nonzero(np.sign(dp[1:]) != np.sign(dp[:-1]))[0]
        roots = [brentq(self._dp, g[i], g[i+1], xtol=1e-15*self._rho_max, rtol=1e-15) for i in idx]
        return roots, [np.sign(dp[i+1]) for i in idx]

    def _branches(self):
        """(vapor spinodal, liquid spinodal, end of the liquid branch) [A^-3].

        Besides the van der Waals loop the MBWR may have extra extrema of
        P(rho): a wiggle inside the loop (below T* = 0.65, out of the fit) and
        a spurious maximum near rho* ~ 1.1 at low T*, far above the liquid.
        The vapor spinodal is the first maximum; the liquid branch starts at
        the first minimum whose following maximum (or rho* = 1.2) lies above
        the vapor spinodal pressure and ends at that maximum. Above T_c the
        spinodals are None.
        """
        roots, signs = self._dp_roots()
        if not roots or signs[0] > 0:                       # supercritical
            ends = [r for r, s in zip(roots, signs) if s < 0]
            return None, None, ends[0] if ends else self._rho_max
        p_v = self._p(roots[0])
        for k in range(1, len(roots), 2):                    # minima
            top = roots[k+1] if k+1 < len(roots) else self._rho_max
            if k+1 >= len(roots) or self._p(top) > p_v:
                return roots[0], roots[k], top
        raise RuntimeError('MBWR isotherm at T* = %g has no liquid branch' % float(self.Tstar))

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
            raise ValueError("phase must be 'vap', 'liq' or a density")
        rv, rl, top = self._branches() if branches is None else branches
        f = lambda r: self._p(r)-p
        if rv is not None and phase == 'vap':
            lo, hi = 1e-300, rv
        else:
            lo = 1e-300 if rv is None else rl
            hi = top
            while hi >= self._rho_max and f(hi) < 0 and hi < 3.0*self._rho_max:   # beyond the fit
                hi *= 1.1
        if f(lo)*f(hi) > 0:
            raise ValueError('no %s root at P = %g Pa, T = %g' % (phase, p*self._kT*1e30, float(self.T)))
        return brentq(f, lo, hi, xtol=1e-300, rtol=1e-15, maxiter=500)

    def phase_density(self, P, phase):
        """Density [A^-3] at pressure P [Pa] on the 'vap' or 'liq' branch.

        Always the root of the requested branch; ValueError if that branch has
        no root at P (e.g. vapor above the spinodal pressure). Above T_c both
        phases give the same root.
        """
        return self._density(float(P)*1e-30/self._kT, phase)

    def _density_vec(self, p, liq, branches, rtol=1e-14, maxiter=100):
        """rho [A^-3] at p = P/kT [A^-3] (1-d tensor), on the liquid branch
        where liq is True and on the vapor branch elsewhere.

        Each element gets the bracket of _density; Newton runs on all of them
        at once and falls back to bisection when a step leaves the bracket.
        On the vapor branch p(rho) is increasing and concave, so Newton from
        the ideal gas density (below the root, as Z < 1) never needs it.
        """
        rv, rl, top = branches
        if rv is None:                                  # supercritical
            liq = torch.ones_like(liq)
        lo = torch.where(liq, 0.0 if rv is None else rl, 0.0)
        hi = torch.where(liq, top, 0.0 if rv is None else rv)
        f = lambda r: r*(1.0+self._mbwr(r, 'z', True))-p
        ext = liq & (hi >= self._rho_max)
        while True:                                     # liquid beyond the fit
            ext = ext & (f(hi) < 0) & (hi < 3.0*self._rho_max)
            if not ext.any():
                break
            hi = torch.where(ext, 1.1*hi, hi)
        bad = (f(lo) > 0) | (f(hi) < 0)
        if bad.any():
            i = int(torch.nonzero(bad)[0])
            raise ValueError('no %s root at P = %g Pa, T = %g'
                             % ('liq' if liq[i] else 'vap', float(p[i])*self._kT*1e30, float(self.T)))
        rho = torch.where(liq, 0.5*(lo+hi), torch.minimum(p, hi))
        for _ in range(maxiter):
            pc, dp = self._p_derivatives(rho, 1)
            res = pc-p
            lo = torch.where(res < 0, rho, lo)
            hi = torch.where(res > 0, rho, hi)
            new = rho-res/dp
            out = ~((new > lo) & (new < hi))           # also catches nan/inf
            new = torch.where(out, 0.5*(lo+hi), new)
            done = torch.all((new-rho).abs() <= rtol*new) or torch.all(hi-lo <= rtol*hi)
            rho = new
            if done:
                break
        return rho

    def density(self, P, phase):
        """Density [A^-3] at P [Pa]: tensor([rho]) for a scalar P, a tensor of
        the shape of P otherwise (all points solved at once).

        phase: 'vap', 'liq', or the density of a previous point (continuation
        along an isotherm; a scalar or one per point): the root on the same
        branch as that density.
        """
        br = self._branches()
        P = torch.as_tensor(P, dtype=torch.float64).detach()
        p = P.reshape(-1)*(1e-30/self._kT)
        if isinstance(phase, str):
            if phase not in ('vap', 'liq'):
                raise ValueError("phase must be 'vap', 'liq' or a density")
            liq = torch.full(p.shape, phase == 'liq')
        else:
            guess = torch.as_tensor(phase, dtype=torch.float64).detach().reshape(-1).expand(p.shape)
            if br[0] is None:
                liq = torch.zeros(p.shape, dtype=torch.bool)
            else:                                       # unstable region: nearest spinodal
                liq = (guess >= br[1]) | ((guess > br[0]) & (guess >= 0.5*(br[0]+br[1])))
        rho = self._density_vec(p, liq, br)
        return rho.reshape(P.shape) if P.dim() > 0 else rho

    def _beta_mu(self, rho):
        """beta mu = ln rho + mu_ex/kT (without ln Lambda^3), elementwise."""
        rho = torch.as_tensor(rho, dtype=torch.float64)
        return torch.log(rho)+self.chemical_potential(rho)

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
            r, dp = r.numpy(), dp.numpy()
            J = np.array([[r[0]*dp[0], -r[1]*dp[1]], [dp[0], -dp[1]]])
            dx = np.linalg.solve(J, -res)
            x = x+dx
            if np.max(np.abs(dx)) < tol:
                break
        return tuple(np.exp(x))

    def coexistence(self, guess=None):
        """Liquid-vapor coexistence at this temperature: (rho_v, rho_l, Psat)
        in A^-3, A^-3 and Pa.

        No initial guess is needed: Psat is the root of mu_l(P) - mu_v(P)
        between the spinodal pressures, where it is unique, polished by a 2x2
        Newton on (rho_v, rho_l). guess = (rho_v, rho_l) [A^-3] skips the
        bracketing (continuation in T).
        """
        from scipy.optimize import brentq
        if guess is None:
            br = self._branches()
            if br[0] is None:
                raise ValueError('T = %g is above the critical temperature' % float(self.T))
            p_hi = self._p(br[0])
            p_lo = max(self._p(br[1]), 1e-10*p_hi)

            def dmu(lnp):
                p = np.exp(lnp)
                rv = self._density(p, 'vap', br)
                rl = self._density(p, 'liq', br)
                return float(self._beta_mu(rl)-self._beta_mu(rv))

            lnp = brentq(dmu, np.log(p_lo)+1e-13, np.log(p_hi)-1e-13, xtol=1e-15, rtol=1e-15)
            p = np.exp(lnp)
            guess = (self._density(p, 'vap', br), self._density(p, 'liq', br))
        rv, rl = self._coexistence_newton(*guess)
        Psat = 0.5*(self._p(rv)+self._p(rl))*self._kT*1e30
        return rv, rl, Psat

    def vapor_pressure(self, P0=None):
        """Saturation pressure [Pa] as tensor([Psat]). P0 is not needed (kept
        for compatibility): see coexistence()."""
        return torch.tensor([self.coexistence()[2]])


# ---------------------------------------------------------------------------
# Functions over temperature, in the cdft units: parameters = {'sigma': A,
# 'epsilon': eps/kB in K}, T in K, rho in A^-3, P in Pa. For a LJ fluid in
# reduced units use {'sigma': 1.0, 'epsilon': 1.0}: then T = T*, rho = rho*
# and P* = P/(kB*1e30).
# ---------------------------------------------------------------------------

def critical_point(parameters, guess=(1.31, 0.31)):
    """Critical point of the MBWR, dP/drho = d2P/drho2 = 0:
    (Tc [K], rho_c [A^-3], Pc [Pa]). guess = (T*, rho*)."""
    from scipy.optimize import fsolve
    eps = float(parameters['epsilon'])
    s3 = float(parameters['sigma'])**3

    def eqs(x):                         # in T*, rho* for a well scaled system
        eos = lj_eos(parameters, x[0]*eps)
        _, dp, d2p = eos._p_derivatives(torch.tensor([x[1]/s3]), 2)
        return [float(dp), float(d2p)*s3]

    Ts, rs = fsolve(eqs, guess, xtol=1e-14)
    Tc, rc = float(Ts)*eps, float(rs)/s3
    return Tc, rc, float(lj_eos(parameters, Tc).pressure(torch.tensor([rc])))


def vle_curve(parameters, Tmin, n=100, dT_min=1e-6):
    """Liquid-vapor coexistence curve from Tmin [K] up to the critical point.

    n temperatures, denser near T_c (T = T_c - (T_c - T_min) s^2), the last
    one at T_c (1 - dT_min); each starts from the previous one, extrapolated
    with the square-root law of the MBWR. The MBWR fit is valid for
    kT/eps >= 0.7.

    Returns a dict with arrays T [K], rho_v, rho_l [A^-3] and P [Pa] (the
    critical point appended as the last entry) and the scalars Tc, rhoc, Pc.
    """
    Tc, rhoc, Pc = critical_point(parameters)
    s = np.linspace(1.0, np.sqrt(dT_min*Tc/(Tc-Tmin)), n)
    T = Tc-(Tc-Tmin)*s**2
    rho_v, rho_l, P = np.empty(n), np.empty(n), np.empty(n)
    guess = None
    for k, Tk in enumerate(T):
        eos = lj_eos(parameters, Tk)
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
