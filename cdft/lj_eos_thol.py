import numpy as np
import torch

torch.set_default_dtype(torch.float64)

pi = np.pi
kB = 1.380649e-23
NA = 6.02214076e23

# Thol, Rutkai, Koester, Lustig, Span & Vrabec, J. Phys. Chem. Ref. Data 45,
# 023101 (2016). Valid for 0.661 <= T* <= 9 and p* <= 65.

TC_STAR = 1.32
RHOC_STAR = 0.31
RHOSTAR_MAX = 1.2       # upper end of the liquid branch searched (rho sigma^3)

_n = np.array([
    0.52080730e-2,  0.21862520e+1, -0.21610160e+1,  0.14527000e+1,
   -0.20417920e+1,  0.18695286e+0, -0.90988445e-1, -0.49745610e+0,
    0.10901431e+0, -0.80055922e+0, -0.56883900e+0, -0.62086250e+0,
   -0.14667177e+1,  0.18914690e+1, -0.13837010e+0, -0.38696450e+0,
    0.12657020e+0,  0.60578100e+0,  0.11791890e+1, -0.47732679e+0,
   -0.99218575e+1, -0.57479320e+0,  0.37729230e-2])

_t = np.array([1.000, 0.320, 0.505, 0.672, 0.843, 0.898, 1.294, 2.590,
               1.786, 2.770, 1.786, 1.205, 2.830, 2.548, 4.650, 1.385,
               1.460, 1.351, 0.660, 1.496, 1.830, 1.616, 4.970])

_d = np.array([4, 1, 1, 2, 2, 3, 5, 2, 2, 3, 1, 1,
               1, 1, 2, 3, 3, 2, 1, 2, 3, 1, 1])

_l = np.array([1, 2, 1, 2, 2, 1])                       # termos 7..12

_eta = np.array([2.067, 1.522, 8.820, 1.722, 0.679, 1.883,
                 3.925, 2.461, 28.20, 0.753, 0.820])     # termos 13..23
_beta = np.array([0.625, 0.638, 3.910, 0.156, 0.157, 0.153,
                  1.160, 1.730, 383.0, 0.112, 0.119])
_gamma = np.array([0.710, 0.860, 1.940, 1.480, 1.490, 1.945,
                   3.020, 1.110, 1.170, 1.330, 0.240])
_epsg = np.array([0.2053, 0.4090, 0.6000, 1.2030, 1.8290, 1.3970,
                  1.3900, 0.5390, 0.9340, 2.3690, 2.4300])


# ---------------------------------------------------------------------------
# Every quantity used here has the form, in delta = rho*/rho_c*,
#
#   S(delta) = P0(delta) + PA(delta) e^-delta + PB(delta) e^-delta^2
#              + sum_j delta^m_j Q_j(delta) exp(-eta_j (delta - eps_j)^2)
#
# with polynomials P0, PA, PB, Q_j. A coefficient set is the dict
# {'p0': [...], 'pA': [...], 'pB': [...], 'g': [(m_j, [...]), ...]}, the
# polynomial coefficients from degree 0 up:
#
#   'f'  : alpha^r = A_res/(N kB T)
#   'z'  : Z - 1 = delta d(alpha^r)/d(delta)
#   'mu' : mu_ex/kT = alpha^r + (Z - 1)
#   'zr' : (Z - 1)/rho = d(alpha^r)/d(rho)        (rho in A^-3)
#   'u'  : U_res/(N kB T) = tau d(alpha^r)/d(tau)
# ---------------------------------------------------------------------------

def _f_set(N1, N2, N3):
    """Coefficient set of sum N_i delta^d_i [e^(-delta^l_i)] [gaussian_i]."""
    p0 = np.zeros(5)
    for i in range(6):
        p0[_d[i]] += N1[i]
    # grupo 2: um polinomio multiplicado por exp(-delta) e outro por
    # exp(-delta^2), conforme l_i
    pA, pB = np.zeros(6), np.zeros(6)
    for j in range(6):
        (pA if _l[j] == 1 else pB)[_d[6+j]] += N2[j]
    g = [(int(_d[12+j]), np.array([N3[j]])) for j in range(11)]
    return {'p0': p0, 'pA': pA, 'pB': pB, 'g': g}


def _pad(c, n):
    return np.concatenate([c, np.zeros(max(0, n-len(c)))])


def _z_set(f):
    """delta d/d(delta) of the set f, term by term:

      delta d/d(delta) [P]               = sum k c_k delta^k
      delta d/d(delta) [P e^-delta]      = (delta P' - delta P) e^-delta
      delta d/d(delta) [P e^-delta^2]    = (delta P' - 2 delta^2 P) e^-delta^2
      delta d/d(delta) [N delta^m G]     = delta^m G N (m + 2 eta eps delta - 2 eta delta^2)
    """
    k = np.arange(len(f['p0']))
    p0 = k*f['p0']
    a = _pad(f['pA'], len(f['pA'])+1)
    pA = np.arange(len(a))*a-np.concatenate([[0.0], a[:-1]])
    b = _pad(f['pB'], len(f['pB'])+2)
    pB = np.arange(len(b))*b-2*np.concatenate([[0.0, 0.0], b[:-2]])
    g = [(m, N[0]*np.array([m, 2*eta*eps, -2*eta]))
         for (m, N), eta, eps in zip(f['g'], _eta, _epsg)]
    return {'p0': p0, 'pA': pA, 'pB': pB, 'g': g}


def _sum_sets(s1, s2):
    add = lambda x, y: _pad(x, max(len(x), len(y)))+_pad(y, max(len(x), len(y)))
    return {'p0': add(s1['p0'], s2['p0']), 'pA': add(s1['pA'], s2['pA']),
            'pB': add(s1['pB'], s2['pB']),
            'g': [(m, add(a, b)) for (m, a), (_, b) in zip(s1['g'], s2['g'])]}


def _over_delta(s, k):
    """S/rho = k S/delta for a set with S(0) = 0 (every term has a factor delta)."""
    for c in (s['p0'], s['pA'], s['pB']):
        assert c[0] == 0.0
    assert all(m >= 1 for m, _ in s['g'])
    return {'p0': k*s['p0'][1:], 'pA': k*s['pA'][1:], 'pB': k*s['pB'][1:],
            'g': [(m-1, k*Q) for m, Q in s['g']]}


def _trim(c):
    c = [float(x) for x in c]
    while c and c[-1] == 0.0:
        c.pop()
    return c


def thol_coefficients(tau, sigma):
    """Coefficient sets ('f', 'z', 'mu', 'zr', 'u') at tau = Tc*/T*, as python
    floats with trailing zeros removed; delta = rho sigma^3/rhoc* for rho in A^-3."""
    tau = float(tau)
    k = float(sigma)**3/RHOC_STAR
    # tudo que depende so de tau sai do caminho quente
    tt = tau**_t
    G3 = np.exp(-_beta*(tau-_gamma)**2)
    N = _n*tt
    N[12:] *= G3
    f = _f_set(N[:6], N[6:12], N[12:])
    z = _z_set(f)
    # tau d/d(tau) of n tau^t [exp(-beta (tau-gamma)^2)]
    Nu = N*_t
    Nu[12:] = N[12:]*(_t[12:]-2*_beta*tau*(tau-_gamma))
    sets = {'f': f, 'z': z, 'mu': _sum_sets(f, z), 'zr': _over_delta(z, k),
            'u': _f_set(Nu[:6], Nu[6:12], Nu[12:])}
    return {name: {'p0': _trim(s['p0']), 'pA': _trim(s['pA']), 'pB': _trim(s['pB']),
                   'g': [(m, _trim(Q)) for m, Q in s['g']]}
            for name, s in sets.items()}


def _horner(c, x):
    """sum c_i x^i for a non-empty list c: a float if c is a constant."""
    if len(c) == 1:
        return c[0]
    out = x*c[-1]+c[-2]
    for a in c[-3::-1]:
        out = out*x+a
    return out


class _HelmholtzEnergy(torch.autograd.Function):
    """alpha^r(rho) with the closed-form derivative d(alpha^r)/drho = (Z-1)/rho.

    Forward keeps no graph and backward saves only rho. Backward is itself
    differentiable (create_graph=True) through the closed form of (Z-1)/rho.
    """

    @staticmethod
    def forward(ctx, rho, eos):
        ctx.save_for_backward(rho)
        ctx.eos = eos
        return eos._eval(rho.detach(), 'f')

    @staticmethod
    def backward(ctx, grad):
        rho, = ctx.saved_tensors
        return grad*ctx.eos._eval(rho, 'zr'), None


class lj_eos():
    """EOS de Thol et al. (2016) com a mesma interface da versao Johnson.

    Troca de uma linha:  from .lj_eos_thol import lj_eos
    """

    def __init__(self, parameters, temperature, device=None):
        # device is kept for compatibility: the coefficients are python
        # floats, so the same object works on any device

        self.parameters = parameters
        self.sigma = self.parameters['sigma']
        self.epsilon = self.parameters['epsilon']
        self.T = temperature
        self.Tstar = self.T/self.epsilon      # 0.661 <= T* <= 9
        self.d = self.sigma*(1+0.2977*self.Tstar)/(1+0.33163*self.Tstar+1.0477e-3*self.Tstar**2)
        self.tau = TC_STAR/float(self.Tstar)

        self._s3 = float(self.sigma)**3
        self._k = self._s3/RHOC_STAR                     # delta = k rho, rho in A^-3
        self._kT = kB*float(self.T)                      # J
        self._rho_max = RHOSTAR_MAX/self._s3
        self._co = thol_coefficients(self.tau, self.sigma)
        self._gauss = [(float(e), float(-h)) for e, h in zip(_epsg, _eta)]

    # --------------------------------------------------------------- Thol
    def _eval(self, rho, name):
        """S(delta) of the coefficient set name ('f', 'z', 'mu', 'zr' or 'u'),
        elementwise at rho [A^-3]. Differentiable by autograd."""
        s = self._co[name]
        x = rho*self._k
        out = torch.zeros_like(x)
        if s['p0']:
            out = out+_horner(s['p0'], x)
        if s['pA']:
            out = out+_horner(s['pA'], x)*torch.exp(-x)
        if s['pB']:
            out = out+_horner(s['pB'], x)*torch.exp(-x*x)
        pw = {1: x}
        for (m, Q), (eps, mh) in zip(s['g'], self._gauss):
            if not Q:
                continue
            dx = x-eps
            term = torch.exp(dx*dx*mh)*_horner(Q, x)
            if m:
                if m not in pw:
                    pw[m] = x**m
                term = term*pw[m]
            out = out+term
        return out

    def helmholtz_energy(self, rho):
        """alpha^r = A_res/(N kB T) at rho [A^-3], elementwise (mesma convencao
        do lj_eos.py).

        Differentiable by autograd (any order), with the closed-form
        d(alpha^r)/drho = (Z-1)/rho in the backward pass.
        """
        if not (torch.is_grad_enabled() and rho.requires_grad):
            return self._eval(rho, 'f')
        return _HelmholtzEnergy.apply(rho, self)

    def chemical_potential_analytic(self, rho):
        """mu_ex/kT = alpha^r + rho d(alpha^r)/drho in closed form, elementwise.

        Meant for the DFT hot loop. Use helmholtz_energy for derivatives.
        """
        with torch.no_grad():
            return self._eval(rho, 'mu')

    def chemical_potential(self, rho):
        """mu_ex/kT at rho [A^-3] (same as chemical_potential_analytic)."""
        return self.chemical_potential_analytic(torch.as_tensor(rho).detach())

    def compressibility_factor(self, rho):
        """Z = P/(rho kB T) = 1 + rho d(alpha^r)/drho, in closed form."""
        rho = torch.as_tensor(rho).detach()
        with torch.no_grad():
            return self._eval(rho, 'z')+1.0

    def pressure(self, rho):
        """P [Pa] at rho [A^-3], elementwise."""
        rho = torch.as_tensor(rho).detach()
        return self.compressibility_factor(rho)*rho*(self._kT*1e30)

    def fugacity_coefficient(self, rho):

        return torch.exp(self.chemical_potential(rho))/self.compressibility_factor(rho)

    def internal_energy(self, rho):
        """Residual internal energy U_res/(N kB T) = tau d(alpha^r)/d(tau) at
        rho [A^-3], elementwise (U_res/(N eps) = internal_energy*T/epsilon),
        in closed form."""
        rho = torch.as_tensor(rho, dtype=torch.float64).detach()
        with torch.no_grad():
            return self._eval(rho, 'u')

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
            z = [self._eval(x, 'z')]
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

        Below T_c the Thol isotherm has, besides the van der Waals loop, an
        extra max-min pair inside it (two wiggles, with large positive and
        negative pressures at low T*), and no extremum above the liquid. The
        vapor spinodal is the first maximum and the liquid spinodal the last
        minimum; the liquid branch ends at the maximum after it, if any, or at
        rho* = 1.2. Above T_c the spinodals are None.
        """
        roots, signs = self._dp_roots()
        if not roots or signs[0] > 0:                       # supercritical
            ends = [r for r, s in zip(roots, signs) if s < 0]
            return None, None, ends[0] if ends else self._rho_max
        minima = [k for k, s in enumerate(signs) if s > 0]
        if not minima:
            raise RuntimeError('Thol isotherm at T* = %g has no liquid branch' % float(self.Tstar))
        k = minima[-1]
        top = roots[k+1] if k+1 < len(roots) else self._rho_max
        return roots[0], roots[k], top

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
            while hi >= self._rho_max and f(hi) < 0 and hi < 3.0*self._rho_max:   # beyond rho_max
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
        """
        rv, rl, top = branches
        if rv is None:                                  # supercritical
            liq = torch.ones_like(liq)
        lo = torch.where(liq, 0.0 if rv is None else rl, 0.0)
        hi = torch.where(liq, top, 0.0 if rv is None else rv)
        f = lambda r: r*(1.0+self._eval(r, 'z'))-p
        ext = liq & (hi >= self._rho_max)
        while True:                                     # liquid beyond rho_max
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

def critical_point(parameters, guess=(TC_STAR, RHOC_STAR)):
    """Critical point of the EOS, dP/drho = d2P/drho2 = 0:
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
    with a square-root law. The Thol EOS is valid for kT/eps >= 0.661.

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
