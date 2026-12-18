"""Isotherm sweeps with the DFT.

sweep_P : grand canonical, sweeps given pressures (bulk densities).
sweep_N : canonical, sweeps the number of molecules N.
Both write a CSV point by point and can save the dft.rho profiles.
"""
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
import torch


# columns of the CSV written by sweep_N, in the order they appear in the file
# P and fugacity in Pa, rho_bulk in 1/A^3, mu = mu/kT (ideal term included),
# time = wall time (s) spent on the point, all attempts included
CSV_COLUMNS_N = ['N_target', 'N_real', 'mu', 'rho_bulk', 'P', 'fugacity',
                 'Omega', 'F_intr', 'F_ext', 'F', 'error', 'iterations',
                 'attempt', 'solver', 'time']

# columns of the CSV written by sweep_P
CSV_COLUMNS_P = ['P', 'fugacity', 'rho_bulk', 'mu', 'N', 'Omega',
                 'F_intr', 'F_ext', 'F', 'error', 'iterations', 'attempt',
                 'solver', 'time']

kB = 1.380649e-23  # J/K


@dataclass
class Isotherm:
    """Result of sweep_P or sweep_N. Arrays have one entry per input point
    (same order as P / N_values), NaN / False where the point did not
    converge.

    kind      : 'P' (grand canonical, sweep_P) or 'N' (canonical, sweep_N)
    P         : pressure (Pa)
    rho_bulk  : bulk density (1/A^3)
    mu        : mu/kT (ideal term included)
    fugacity  : fugacity (Pa)
    N         : number of molecules actually obtained
    N_target  : imposed N (sweep_N only; None for sweep_P)
    Omega     : grand potential
    F         : Helmholtz free energy (F = F_intr + F_ext)
    F_intr    : intrinsic Helmholtz free energy
    F_ext     : external potential contribution
    error     : final solver error (also filled for failed points)
    iterations: solver iterations of the attempt that converged
    time      : wall time (s) spent on the point, all attempts included
                (also filled for failed points)
    ok        : True where the point converged
    total_time: wall time (s) of the whole sweep
    last_good : last converged density profile (torch tensor)
    """
    kind: str
    P: np.ndarray
    rho_bulk: np.ndarray
    mu: np.ndarray
    fugacity: np.ndarray
    N: np.ndarray
    Omega: np.ndarray
    F: np.ndarray
    F_intr: np.ndarray
    F_ext: np.ndarray
    error: np.ndarray
    iterations: np.ndarray
    time: np.ndarray
    ok: np.ndarray
    total_time: float = 0.0
    last_good: object = None
    N_target: np.ndarray = None

    @classmethod
    def empty(cls, kind, n):
        nan = lambda: np.full(n, np.nan)
        return cls(kind=kind, P=nan(), rho_bulk=nan(), mu=nan(),
                   fugacity=nan(), N=nan(), Omega=nan(), F=nan(),
                   F_intr=nan(), F_ext=nan(), error=nan(),
                   iterations=nan(), time=nan(),
                   ok=np.zeros(n, dtype=bool))

    def __len__(self):
        return len(self.ok)

    def to_dataframe(self, only_converged=False):
        """The arrays as a pandas DataFrame (one row per point)."""
        cols = dict(P=self.P, rho_bulk=self.rho_bulk, mu=self.mu,
                    fugacity=self.fugacity, N=self.N, Omega=self.Omega,
                    F=self.F, F_intr=self.F_intr, F_ext=self.F_ext,
                    error=self.error, iterations=self.iterations,
                    time=self.time, ok=self.ok)
        if self.N_target is not None:
            cols = dict(N_target=self.N_target, **cols)
        df = pd.DataFrame(cols)
        return df[df.ok].reset_index(drop=True) if only_converged else df


def fugacity_from_mu(T, mu):
    """Fugacity in Pa from mu/kT = ln(rho_b) + mu_ex/kT (rho_b in 1/A^3).

    f = phi P = kB T rho_b exp(mu_ex/kT) = kB T exp(mu/kT), with the 1e30
    converting 1/A^3 to 1/m^3 (same convention as eos.pressure).
    """
    return kB*float(T)*1e30*np.exp(float(mu))

# Fallbacks tried, in order, when a point does not converge. Each attempt
# restarts from the same initial profile (the last converged one), never from
# what a failed attempt left behind. Entries without 'tol' get the sweep's tol.
DEFAULT_ATTEMPTS = [
    dict(solver='fire', alpha0=0.2, dt=0.02, max_it=20000),
    dict(solver='fire', alpha0=0.2, dt=0.01, max_it=40000),
    dict(solver='fire', alpha0=0.1, dt=0.005, max_it=40000),
    dict(solver='picard', alpha0=0.02, max_it=50000),
]


def bulk_density_from_mu(eos, mu, rho_guess, tol=1e-12, max_it=200):

    mu = float(mu)

    def f(rho):
        r = torch.tensor([float(rho)])
        return float(torch.log(r)+eos.chemical_potential(r))-mu

    r0 = float(rho_guess)
    r1 = r0*1.01
    f0, f1 = f(r0), f(r1)
    for _ in range(max_it):
        if abs(f1-f0) < 1e-300:
            break
        r2 = r1-f1*(r1-r0)/(f1-f0)
        if r2 <= 0.0:
            r2 = 0.5*r1
        r0, f0, r1 = r1, f1, r2
        f1 = f(r1)
        if abs(f1) < tol:
            break
    return r1


def check_canonical(dft, bulk_density, fmt='ASWB', solver='anderson', **kw):

    dft.equilibrium_density_profile(bulk_density, fmt=fmt, solver=solver, **kw)
    N = float(dft.total_molecules)
    mu_gc = float(dft.mu)

    dft.equilibrium_density_profile(fmt=fmt, solver=solver, N_target=N, **kw)
    mu_c = float(dft.mu)
    N_back = float(dft.total_molecules)

    print("grand canonical : mu = %.10f   N = %.10f" % (mu_gc, N))
    print("canonical (fixed N): mu = %.10f   N = %.10f" % (mu_c, N_back))
    print("mu error = %.3e   N error = %.3e"
          % (abs(mu_c-mu_gc), abs(N_back-N)))
    return abs(mu_c-mu_gc), abs(N_back-N)


def _prepare_attempts(attempts, tol):
    attempts = [dict(a) for a in attempts]
    if not attempts:
        raise ValueError("attempts must contain at least one solver setting")
    for a in attempts:
        a.setdefault('tol', tol)
    return attempts


def _extrapolate(history, x):
    """Profile at x, from the last two converged ones: ln(rho) is linear in x
    (ln(rho_bulk) or ln(N)). history holds up to two (x, rho) pairs.

    Returns None when there is nothing to extrapolate. The local change of
    ln(rho) is limited to twice the change of x (in the Henry regime the two
    are equal), so that two points on different branches (capillary
    condensation in between) do not give an absurd profile.
    """
    if len(history) < 2:
        return None
    (x0, rho0), (x1, rho1) = history
    dx = x-x1
    if x1 == x0 or dx == 0.0 or not np.isfinite([x0, x1, x]).all():
        return None
    step = torch.log(rho1/rho0).mul_(dx/(x1-x0)).clamp_(-2.0*abs(dx), 2.0*abs(dx))
    rho = step.exp_().mul_(rho1)
    return rho if bool(torch.isfinite(rho).all()) else None


class _FirstAttempt():
    """Index (k) of the entry of `attempts` to try first at the next point:
    the one that converged last. Fallbacks are usually slower, so entry 0 is
    tried again after 1 point; each time it fails again the wait doubles
    (2, 4, 8, ... points), and it goes back to 1 once entry 0 converges."""

    def __init__(self):
        self.k = 0
        self.wait = 1
        self.left = 0

    def converged(self, k):
        if k == 0:
            self.k, self.wait = 0, 1
        elif self.k == 0:           # entry 0 was tried and failed
            self.k, self.left = k, self.wait
            self.wait *= 2
        else:
            self.left -= 1
            self.k = k if self.left > 0 else 0


def solve_point(dft, guess, attempts, fmt='ASWB', logoutput=False,
                bulk_density=None, N_target=None, first=0, extrapolated=None):
    """Solve one point, trying each entry of `attempts` in order.

    The order starts at index `first` and wraps around. If `extrapolated` (a
    profile) is given, entry `first` starts from it; if that fails, the other
    entries follow from `guess`, and `first` from `guess` comes last (a point
    where the extrapolation fails is usually hard for `first` anyway).

    Grand canonical if `bulk_density` is given, canonical if `N_target` is.
    Every other attempt starts from a copy of `guess` (None: from whatever is
    in dft.rho). Returns (ok, err, k) where k is the index of the attempt that
    converged (or of the last one tried). An attempt counts as converged only
    if its final error is finite and <= its own tol.
    """
    if N_target is not None:
        label = "N=%.6f" % float(N_target)
    else:
        label = "rho_b=%.6e" % float(bulk_density)
    err = float('nan')
    n = len(attempts)
    trials = [((first+j) % n, guess) for j in range(n)]
    if extrapolated is not None:
        trials = [(first, extrapolated)]+trials[1:]+[(first, guess)]
    for j, (k, start) in enumerate(trials):
        kw = attempts[k]
        if start is not None:
            dft.rho = start.clone()
        try:
            dft.equilibrium_density_profile(bulk_density, fmt=fmt,
                                            logoutput=logoutput,
                                            N_target=N_target, **kw)
        except Exception as exc:
            print("  %s attempt %d (%s) raised: %s"
                  % (label, k, kw.get('solver'), exc))
            continue
        err = float(dft.error)
        if np.isfinite(err) and err <= kw['tol']:
            return True, err, k
        if j+1 < len(trials):
            print("  %s attempt %d (%s%s) did not converge (err=%.2e), "
                  "trying %s" % (label, k, kw.get('solver'),
                                 ', extrapolated guess' if len(trials) > n
                                 and j == 0 else '', err,
                                 attempts[trials[j+1][0]].get('solver')))
    return False, err, trials[-1][0]


def save_rho(rho, value, rho_prefix):
    """Save rho to '<rho_prefix><value>.pt' and return the file name.

    rho_prefix may include a folder ('perfis/rho_N='); it is created if
    needed.
    """
    fname = '%s%.6e.pt' % (rho_prefix, float(value))
    folder = os.path.dirname(fname)
    if folder:
        os.makedirs(folder, exist_ok=True)
    torch.save(rho.detach().cpu(), fname)
    return fname


def _check_save_every(save_every):
    if save_every is not None and int(save_every) < 1:
        raise ValueError("save_every must be an integer >= 1 or None")


def sweep_P(dft, P, bulk_density, order=None, rho_start=None, fmt='ASWB',
            tol=1e-8, attempts=None, save_csv=False, csv_path='isotherm.csv',
            overwrite=True, stop_on_fail=True, save_every=None, save_on_fail=True,
            rho_prefix='rho_pressure=', logoutput=False, extrapolate=True):
    """Grand canonical sweep over pressures, in the order given by `order`.

    P, bulk_density : arrays of the same length; point i is solved at
                   bulk_density[i] and labelled by P[i].
    order        : indices of P / bulk_density to visit, in order (e.g.
                   range(n) for adsorption, reversed(range(n)) for
                   desorption). None means range(len(P)).
    rho_start    : initial profile; None starts from the current dft.rho.
    attempts     : solver settings tried in order at each point. None means
                   DEFAULT_ATTEMPTS; an entry without 'tol' gets `tol`. Each
                   point starts from the entry that converged last (see
                   _FirstAttempt).
    extrapolate  : True (default) starts each point from ln(rho) extrapolated
                   linearly in ln(bulk_density) from the last two converged
                   points, falling back to the last one if it fails. False
                   always starts from the last converged profile.
    save_csv     : False (default) writes no CSV; True writes csv_path.
    csv_path     : CSV with one row per CONVERGED point, written as soon as
                   the point converges (used only if save_csv=True).
                   overwrite=False appends to an existing CSV (to resume an
                   isotherm).
    stop_on_fail : True stops the isotherm at the first point no attempt can
                   converge; False skips the point and goes on.
    save_every   : save dft.rho every 'save_every' CONVERGED points
                   (1 = all, 5 = the 5th, the 10th, ...). None (default)
                   saves no profile during the sweep.
    save_on_fail : if the last point of 'order' did not converge, save the
                   last converged profile, to restart from there.
                   Independent of save_every; False disables.
    rho_prefix   : profiles go to '<rho_prefix><P>.pt'. May include a
                   folder: 'perfis/rho_pressure='.

    Returns an Isotherm (kind='P'): iso.P, iso.N, iso.Omega, iso.mu, ...,
    arrays with len(P) entries (NaN / False where not converged), and
    iso.last_good, the last converged profile.
    """
    P = np.asarray(P)
    npres = len(P)
    if len(bulk_density) != npres:
        raise ValueError("P and bulk_density must have the same length")
    order = list(range(npres)) if order is None else list(order)
    attempts = _prepare_attempts(
        DEFAULT_ATTEMPTS if attempts is None else attempts, tol)
    _check_save_every(save_every)
    if not save_csv:
        csv_path = None

    iso = Isotherm.empty('P', npres)
    iso.P[:] = P
    iso.rho_bulk[:] = [float(b) for b in bulk_density]
    N, Om, ok = iso.N, iso.Omega, iso.ok

    if csv_path is not None and (overwrite or not os.path.exists(csv_path)):
        pd.DataFrame(columns=CSV_COLUMNS_P).to_csv(csv_path, index=False)

    if rho_start is not None:
        dft.rho = rho_start.clone()
    guess = dft.rho.detach().clone()
    last_good = guess
    history = []
    first = _FirstAttempt()
    i_good = None
    n_conv = 0
    t_sweep = time.perf_counter()
    for i in order:
        t0 = time.perf_counter()
        x = np.log(iso.rho_bulk[i])
        good, err, k = solve_point(dft, guess, attempts, fmt=fmt,
                                   logoutput=logoutput,
                                   bulk_density=bulk_density[i], first=first.k,
                                   extrapolated=_extrapolate(history, x)
                                   if extrapolate else None)
        iso.time[i] = time.perf_counter()-t0
        iso.error[i] = err
        ok[i] = good
        if not good:
            print("P = %.6e did not converge with any attempt (err = %.2e)"
                  % (float(P[i]), err))
            if stop_on_fail:
                break
            continue

        N[i] = float(dft.total_molecules)
        Om[i] = float(dft.Omega)
        mu_i = float(dft.mu)
        iso.mu[i] = mu_i
        iso.fugacity[i] = fugacity_from_mu(dft.T, mu_i)
        iso.F[i] = float(dft.F)
        iso.F_intr[i] = float(dft.F_intr)
        iso.F_ext[i] = float(dft.F_ext)
        iso.iterations[i] = int(getattr(dft, 'it', -1))
        guess = dft.rho.detach().clone()
        last_good = guess
        if extrapolate:
            history = history[-1:]+[(x, guess)]
        first.converged(k)
        i_good = i
        n_conv += 1

        if save_every is not None and n_conv % int(save_every) == 0:
            save_rho(last_good, P[i], rho_prefix)

        if csv_path is not None:
            row = dict(P=float(P[i]), fugacity=iso.fugacity[i],
                       rho_bulk=float(bulk_density[i]), mu=mu_i,
                       N=N[i], Omega=Om[i],
                       F_intr=iso.F_intr[i], F_ext=iso.F_ext[i],
                       F=iso.F[i], error=err,
                       iterations=int(iso.iterations[i]), attempt=k,
                       solver=attempts[k]['solver'], time=iso.time[i])
            pd.DataFrame([row], columns=CSV_COLUMNS_P).to_csv(
                csv_path, mode='a', header=False, index=False,
                float_format='%.12e')

    if save_on_fail and order and not ok[order[-1]]:
        if i_good is None:
            print("no point converged: no profile saved")
        else:
            fname = save_rho(last_good, P[i_good], rho_prefix)
            print("incomplete isotherm: profile of P = %.6e saved to %s"
                  % (float(P[i_good]), fname))

    # a failed attempt leaves garbage in dft.rho; restore the last good one
    dft.rho = last_good.clone()
    iso.last_good = last_good
    iso.total_time = time.perf_counter()-t_sweep
    return iso


def sweep_N(dft, N_values, rho_start=None, fmt='ASWB', solver='anderson',
            tol=1e-8, rho_bulk_guess=1e-8, logoutput=False,
            save_csv=False, csv_path='sweep_N.csv', overwrite=True,
            attempts=None,
            save_every=None, save_on_fail=True, rho_prefix='rho_N=',
            extrapolate=True, **solver_kw):
    """Canonical sweep over N.

    With save_csv=True, each converged point is written to csv_path as soon
    as it converges (one row per point), so an interrupted run keeps
    everything already computed. Columns: see CSV_COLUMNS_N.

    save_csv : False (default) writes no CSV; True writes csv_path.
    csv_path : output file (used only if save_csv=True).
    overwrite: True recreates the file (header only) at the start;
               False appends to an existing file (to resume a run).

    attempts : list of solver settings tried in order at each point until
               one converges. None (default) means: first the solver given
               by `solver`, `tol` and **solver_kw, then DEFAULT_ATTEMPTS.
               Pass your own list to change this; an entry without 'tol'
               gets `tol`. To disable fallbacks: attempts=[dict(
               solver='anderson', tol=1e-8)].
               The CSV records which attempt converged ('attempt', 'solver').
               Each point starts from the entry that converged last (see
               _FirstAttempt).

    extrapolate: True (default) starts each point from ln(rho) extrapolated
               linearly in ln(N) from the last two converged points, falling
               back to the last one if it fails. False always starts from the
               last converged profile.

    save_every  : save dft.rho every 'save_every' CONVERGED points
                  (1 = all, 5 = the 5th, the 10th, ...). None (default)
                  saves no profile during the sweep.
    save_on_fail: if the last point of N_values did not converge, save the
                  last converged profile, to restart from there.
                  Independent of save_every; False disables.
    rho_prefix  : profiles go to '<rho_prefix><N_target>.pt'. May include
                  a folder: 'perfis/rho_N='. Load with torch.load(fname)
                  and pass as rho_start.

    Points where every attempt fails are only printed, never written.
    Returns an Isotherm (kind='N'): iso.N (N actually obtained),
    iso.N_target, iso.mu, iso.P, iso.Omega, ..., arrays with len(N_values)
    entries (NaN / False where not converged), and iso.last_good.
    """
    primary = dict(solver=solver, tol=tol, **solver_kw)
    if attempts is None:
        attempts = [primary]+DEFAULT_ATTEMPTS
    attempts = _prepare_attempts(attempts, tol)
    _check_save_every(save_every)
    if not save_csv:
        csv_path = None

    n = len(N_values)
    iso = Isotherm.empty('N', n)
    iso.N_target = np.array([float(v) for v in N_values])
    mu, P, Om, N_real, ok = iso.mu, iso.P, iso.Omega, iso.N, iso.ok

    if csv_path is not None and (overwrite or not os.path.exists(csv_path)):
        pd.DataFrame(columns=CSV_COLUMNS_N).to_csv(csv_path, index=False)

    if rho_start is not None:
        dft.rho = rho_start.clone()
    guess = dft.rho.detach().clone()
    rb = rho_bulk_guess
    history = []
    first = _FirstAttempt()
    i_good = None
    n_conv = 0

    t_sweep = time.perf_counter()
    for i, N in enumerate(N_values):
        t0 = time.perf_counter()
        x = np.log(float(N))
        converged, err, k = solve_point(dft, guess, attempts, fmt=fmt,
                                        logoutput=logoutput, N_target=N,
                                        first=first.k,
                                        extrapolated=_extrapolate(history, x)
                                        if extrapolate else None)
        iso.time[i] = time.perf_counter()-t0
        iso.error[i] = err
        if not converged:
            print("  N=%.6f did not converge with any of the %d attempts "
                  "(last err=%.2e)" % (N, len(attempts), err))
            continue

        mu[i] = float(dft.mu)
        Om[i] = float(dft.Omega)
        N_real[i] = float(dft.total_molecules)
        rb = bulk_density_from_mu(dft.eos, mu[i], rb)
        P[i] = float(dft.eos.pressure(torch.tensor([rb])))
        iso.rho_bulk[i] = rb
        iso.fugacity[i] = fugacity_from_mu(dft.T, mu[i])
        iso.F[i] = float(dft.F)
        iso.F_intr[i] = float(dft.F_intr)
        iso.F_ext[i] = float(dft.F_ext)
        iso.iterations[i] = int(getattr(dft, 'it', -1))
        ok[i] = True
        guess = dft.rho.detach().clone()
        if extrapolate:
            history = history[-1:]+[(x, guess)]
        first.converged(k)
        i_good = i
        n_conv += 1

        if save_every is not None and n_conv % int(save_every) == 0:
            save_rho(guess, N, rho_prefix)

        if csv_path is not None:
            row = {'N_target': float(N), 'N_real': N_real[i], 'mu': mu[i],
                   'rho_bulk': rb, 'P': P[i],
                   'fugacity': iso.fugacity[i],
                   'Omega': Om[i],
                   'F_intr': iso.F_intr[i], 'F_ext': iso.F_ext[i],
                   'F': iso.F[i], 'error': err,
                   'iterations': int(iso.iterations[i]),
                   'attempt': k, 'solver': attempts[k]['solver'],
                   'time': iso.time[i]}
            # mode 'a' opens, writes and closes: the row is on disk on return
            pd.DataFrame([row], columns=CSV_COLUMNS_N).to_csv(
                csv_path, mode='a', header=False, index=False,
                float_format='%.12e')

        if logoutput:
            print("N=%.6f  mu=%.6f  P=%.6e Pa  |N-N_target|=%.2e  [%s]"
                  % (N, mu[i], P[i], abs(N_real[i]-N), attempts[k]['solver']))

    if save_on_fail and n and not ok[-1]:
        if i_good is None:
            print("no point converged: no profile saved")
        else:
            fname = save_rho(guess, N_values[i_good], rho_prefix)
            print("incomplete sweep: profile of N = %.6f saved to %s"
                  % (float(N_values[i_good]), fname))

    iso.last_good = guess
    iso.total_time = time.perf_counter()-t_sweep
    return iso


def read_sweep(csv_path):
    """Read one or more sweep_N CSV files back, sorted by N_real, with
    duplicate N_target rows (e.g. a resumed run) reduced to the last one.

    csv_path: a path or a list of paths (e.g. an adsorption and a desorption
    sweep written to separate files).
    """
    paths = [csv_path] if isinstance(csv_path, (str, os.PathLike)) else csv_path
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df.drop_duplicates(subset='N_target', keep='last')
    return df.sort_values('N_real').reset_index(drop=True)


def maxwell_construction(N, mu, T=None):
    """Equilibrium transition by the equal-area construction in the mu(N) loop.

    mu is mu/kT (ideal term included), as in sweep_N's CSV. If the temperature
    T (K) is given, the fugacities (Pa) at coexistence and at the two spinodals
    are also returned, as f_eq, f_sp_ads and f_sp_des (see fugacity_from_mu).

    Condition:   integral_{N1}^{N2} [ mu(N) - mu_eq ] dN = 0

    where N1 and N2 are the points at which mu(N) = mu_eq on the TWO STABLE BRANCHES.
    The integral is taken between N1 and N2, not over the entire array: outside this
    interval, mu - mu_eq does not change sign, and the two external contributions
    only cancel if the loop is symmetric. For an asymmetric loop -- which is the
    realistic case -- integrating over the entire array shifts mu_eq.

    This is equivalent to the DOUBLE-TANGENT construction in F(N): the line that
    touches F at N1 and N2 has slope mu_eq, and the physical F in the interval is
    given by this line (the convex envelope of F).

    Independent verification: with the correct mu_eq, the two minima of
    W(N) = F(N) - mu_eq N are at the SAME HEIGHT.
    """

    N = np.asarray(N, dtype=float)
    mu = np.asarray(mu, dtype=float)
    good = np.isfinite(mu) & np.isfinite(N)
    N, mu = N[good], mu[good]
    o = np.argsort(N)
    N, mu = N[o], mu[o]

    d = np.diff(mu)
    turns = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]+1
    if len(turns) < 2:
        return {'hysteresis': False}
    i1, i2 = turns[0], turns[-1]          # spinodals
    mu_sp_ads, mu_sp_des = mu[i1], mu[i2]

    def area(m):
        N1 = brentq(lambda z: np.interp(z, N[:i1+1], mu[:i1+1])-m, N[0], N[i1])
        N2 = brentq(lambda z: np.interp(z, N[i2:], mu[i2:])-m, N[i2], N[-1])
        s = (N >= N1) & (N <= N2)
        Ns = np.r_[N1, N[s], N2]
        ms = np.r_[m, mu[s], m]
        return np.trapezoid(ms-m, Ns), N1, N2

    # mu_eq must be reachable on BOTH stable branches: the low-N branch spans
    # [mu[0], mu[i1]] and the high-N branch [mu[i2], mu[-1]]. Using only the
    # spinodals as the bracket fails when the sweep stops before a branch
    # reaches the other spinodal's mu.
    lo = max(min(mu[0], mu[i1]), min(mu[i2], mu[-1]))
    hi = min(max(mu[0], mu[i1]), max(mu[i2], mu[-1]))
    eps = 1e-12*(hi-lo)
    if not hi > lo or area(lo+eps)[0]*area(hi-eps)[0] > 0.0:
        raise ValueError(
            "the sweep does not extend far enough along the stable branches "
            "to close the equal-area construction: extend N_values below "
            "N=%.6g and/or above N=%.6g" % (N[0], N[-1]))
    mu_eq = brentq(lambda m: area(m)[0], lo+eps, hi-eps, xtol=1e-14)
    _, N1, N2 = area(mu_eq)

    res = {'hysteresis': True, 'mu_eq': mu_eq,
           'N_coex_vap': N1, 'N_coex_liq': N2,
           'mu_spinodal_ads': mu_sp_ads, 'N_spinodal_ads': N[i1],
           'mu_spinodal_des': mu_sp_des, 'N_spinodal_des': N[i2]}
    if T is not None:
        res.update(f_eq=fugacity_from_mu(T, mu_eq),
                   f_sp_ads=fugacity_from_mu(T, mu_sp_ads),
                   f_sp_des=fugacity_from_mu(T, mu_sp_des))
    return res


def check_maxwell(N, mu, Om, mu_eq, F=None):
    """Independent check of the Maxwell construction, plus the barrier.

    With the correct mu_eq the two minima of W = F - mu_eq N sit at the
    SAME height, so dW should be ~0. The maximum between them is the
    nucleation barrier, in kT -- the quantity the grand canonical route
    cannot provide.

    F: optional total Helmholtz energy (the 'F' column of sweep_N's CSV).
       If given it is used directly; otherwise F = Omega + mu N, which is
       the same quantity reconstructed from Omega.
    """
    N = np.asarray(N, float)
    if F is None:
        F = np.asarray(Om, float)+np.asarray(mu, float)*N
    W = np.asarray(F, float)-mu_eq*N
    d = np.diff(W)
    t = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]+1
    # Classify by the SIGN of the derivative, not by position in the list:
    # a numerical plateau at the top yields two indices for the same
    # maximum, and then t[0], t[1], t[2] stops being (min, max, min).
    mins = [i for i in t if d[i] > 0]
    maxs = [i for i in t if d[i] < 0]
    if len(mins) < 2 or len(maxs) < 1:
        return None
    i1, i2 = mins[0], mins[-1]
    im = max(maxs, key=lambda i: W[i])
    return dict(dW=W[i2]-W[i1],
                barrier=W[im]-0.5*(W[i1]+W[i2]),
                N_min1=N[i1], N_max=N[im], N_min2=N[i2])