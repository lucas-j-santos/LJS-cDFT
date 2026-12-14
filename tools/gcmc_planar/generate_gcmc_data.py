"""Generate GCMC training profiles for cdft.neural with gcmc_planar.

Each sample: a random planar V_ext(z) (cdft.neural.random_planar_potential, the
protocol of Sammueller et al., PNAS 2023), a temperature from --temps and a
chemical potential chosen from a target bulk density, beta*mu = ln rho_b +
beta*mu_ex(rho_b) with the Johnson MBWR EOS (cdft.lj_eos). The GCMC profile is
written as an .npz that cdft.neural.load_profile reads directly (keys z, rho,
vext, T, beta_mu) plus rho_err, N_mean, rho_b (the bulk density that set
beta_mu, used to solve the DFT at the same state) and the run settings.

Below the MBWR critical temperature the target densities are drawn only from
the stable bulk states, rho* <= rho_v* - margin or rho* >= rho_l* + margin
(MBWR coexistence, --binodal-margin), with probability proportional to the
length of each interval. A target inside the binodal would give a beta*mu from
the van der Waals loop: the GCMC then ends in another phase than rho_b, so the
stored rho_b (used for the DFT solutions) would be wrong. --allow-two-phase
restores uniform sampling over the whole --rho-star-range.

Low temperatures (--mu-sampling coex)
-------------------------------------
Near the triple point (T* = 0.7 is just above T_tr* ~ 0.69) the stable liquid
only spans rho_l* = 0.843 to the freezing density 0.854, and the vapour
rho* < 0.002: drawing rho* is useless there. With --mu-sampling coex, below T_c:

* beta*mu = beta*mu_coex(T) + d, with d drawn uniformly in --dbmu-range
  (relative to MBWR coexistence; d < 0 bulk vapour, d > 0 bulk liquid).
* Freezing (Khrapak & Morfill, J. Chem. Phys. 134, 094108 (2011): T* = 2.29
  rho_f*^4 - 0.71 rho_f*^2) sets d_f = beta*mu_MBWR(rho_f) - beta*mu_coex, the
  upper limit of d (--freeze-margin below it): the bulk is never above
  freezing. Attractive regions of V_ext can still freeze locally; those
  profiles are detected (below) and rejected. --freeze-cap lda would also keep
  every --freeze-width region below freezing in the local-density
  approximation, but that is far too strict at low T: it ignores the interface
  cost of condensing in a finite well (Kelvin), and in a pilot at T* = 0.7 it
  left every box empty.
* Start: the LDA profile rho(z) = rho_MBWR(d - beta*V(z)) on the stable branch
  (vapour for d - beta*V < 0, liquid above, capped at rho_f), passed to
  gcmc_planar as init_profile: liquid where the LDA says liquid, vapour
  elsewhere. Wells whose liquid is not stable (interface cost) evaporate during
  equilibration; wells that should condense do not have to nucleate.
* Capillary hysteresis: at T* = 0.7 most potentials hold a condensed state
  (LDA start) and a much emptier one (empty start), both stable over a long
  production run. Both are valid c1 data; --branches empty runs the empty start
  (the adsorption branch, names ending in 'a') with the same V_ext and mu,
  --branches both runs the two.
* gcmc_planar measures the solid-like fraction (q6 bonds); collect moves the
  profiles with solid_max > --max-solid, or with a jump of N between the first
  and second half of production (phase change), to <out>/rejected/.
Above T_c --mu-sampling coex falls back to the rho* sampling.

The grid is the planar dft1d grid: nz cells over Lz, centres (j + 1/2) Lz/nz.
Train with neural_dft1d(params, T, Lz, nz, ...) using the same Lz and nz.

Modes
-----
  run      prepare + run locally in parallel (--jobs) + collect   (default)
  prepare  write the V_ext tables and commands.txt (one gcmc_planar call per
           line, e.g. for a cluster job array), nothing is run
  collect  convert finished gcmc_planar outputs in --out into .npz files

Example
-------
  python generate_gcmc_data.py --sigma 3.73 --epsilon 148 --temps 150 180 240 300 \
      --n-per-T 100 --out data/gcmc --jobs 8
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))      # repository root, for cdft

from cdft.neural import random_planar_potential  # noqa: E402


def mbwr_beta_mu(sigma, epsilon, T, rho_b):
    """beta*mu (Lambda = 1 A) of the bulk LJ fluid at rho_b [1/A^3], MBWR EOS."""
    import torch
    from cdft.lj_eos import lj_eos
    eos = lj_eos({'sigma': sigma, 'epsilon': epsilon}, T)
    mu_ex = float(eos.chemical_potential(torch.tensor([float(rho_b)]).clone()))
    return float(np.log(rho_b))+mu_ex


def stable_rho_star_intervals(sigma, epsilon, T, lo, hi, margin, Tc):
    """Intervals of rho* in [lo, hi] outside the MBWR binodal at T (widened by
    margin on each side), and the coexistence densities (rho_v*, rho_l*), or
    None above Tc."""
    if T >= Tc:
        return [(lo, hi)], None
    from cdft.lj_eos import lj_eos
    rv, rl, _ = lj_eos({'sigma': sigma, 'epsilon': epsilon}, T).coexistence()
    rv, rl = rv*sigma**3, rl*sigma**3
    iv = [(lo, min(hi, rv-margin)), (max(lo, rl+margin), hi)]
    iv = [(a, b) for a, b in iv if b > a]
    if not iv:
        raise ValueError(f'T = {T} K: no stable density in [{lo}, {hi}] outside the binodal '
                         f'({rv:.4f}, {rl:.4f}) +- {margin}')
    return iv, (rv, rl)


def draw(rng, intervals):
    """Uniform over a union of disjoint intervals."""
    w = np.array([b-a for a, b in intervals])
    a, b = intervals[rng.choice(len(intervals), p=w/w.sum())]
    return rng.uniform(a, b)


def freezing_rho_star(Tstar):
    """Fluid density at freezing, Khrapak & Morfill (2011): T* = 2.29 x^2 - 0.71 x, x = rho*^2."""
    x = (0.71+np.sqrt(0.71**2+4*2.29*Tstar))/(2*2.29)
    return float(np.sqrt(x))


class CoexState:
    """MBWR coexistence, freezing and stable-branch densities at one T < T_c."""

    def __init__(self, sigma, epsilon, T, npts=400):
        import torch
        from cdft.lj_eos import lj_eos
        self.eos = lj_eos({'sigma': sigma, 'epsilon': epsilon}, T)
        s3 = sigma**3
        self.rho_v, self.rho_l, _ = self.eos.coexistence()
        self.rho_f = freezing_rho_star(T/epsilon)/s3
        if self.rho_f <= self.rho_l:
            raise ValueError(f'T = {T} K: freezing density {self.rho_f*s3:.4f} <= rho_l* {self.rho_l*s3:.4f} '
                             '(below the triple point)')
        bmu = lambda r: self.eos._beta_mu(torch.tensor(np.array(r, dtype=float))).numpy()  # noqa: E731
        self.bmu_coex = float(0.5*(bmu([self.rho_v])[0]+bmu([self.rho_l])[0]))
        self.rv_tab = np.geomspace(self.rho_v*1e-12, self.rho_v, npts)
        self.dv_tab = bmu(self.rv_tab)-self.bmu_coex          # increasing, ends at ~0
        self.rl_tab = np.linspace(self.rho_l, self.rho_f, npts)
        self.dl_tab = bmu(self.rl_tab)-self.bmu_coex          # increasing, starts at ~0
        self.d_f = float(self.dl_tab[-1])
        if np.any(np.diff(self.dv_tab) <= 0) or np.any(np.diff(self.dl_tab) <= 0):
            raise ValueError(f'T = {T} K: MBWR mu not monotonic on the stable branches')

    def density(self, d):
        """Bulk density [1/A^3] on the stable branch at beta*mu - beta*mu_coex = d (array)."""
        d = np.asarray(d, dtype=float)
        out = np.empty_like(d)
        v = d < 0
        dv = d[v]
        lo = dv < self.dv_tab[0]                               # far below: ideal gas
        out_v = np.exp(np.interp(dv, self.dv_tab, np.log(self.rv_tab)))
        out_v[lo] = self.rv_tab[0]*np.exp(dv[lo]-self.dv_tab[0])
        out[v] = out_v
        out[~v] = np.interp(np.minimum(d[~v], self.d_f), self.dl_tab, self.rl_tab)
        return out


def window_min_mean(bv, width):
    """Smallest mean of bv over periodic windows of `width` cells without excluded cells."""
    nz = len(bv)
    best = np.inf
    for j in range(nz):
        w = bv[(j+np.arange(width)) % nz]
        if np.all(np.isfinite(w)):
            best = min(best, float(w.mean()))
    return best


def parse_header(path):
    meta = {}
    with open(path) as f:
        for line in f:
            if not line.startswith('#'):
                break
            if '=' in line:
                k, v = line[1:].split('=', 1)
                meta[k.strip()] = v.strip()
    return meta


def prepare(a):
    out = Path(a.out)
    (out/'runs').mkdir(parents=True, exist_ok=True)
    sigma, eps = a.sigma, a.epsilon
    Lz, Lxy = a.Lz_sigma*sigma, a.Lxy_sigma*sigma
    nz = a.nz or int(round(a.Lz_sigma/a.dz_sigma))
    dz = Lz/nz
    z = (np.arange(nz)+0.5)*dz
    rng = np.random.default_rng(a.seed)
    exe = Path(a.exe).resolve()
    commands, manifest, coex = [], [], {}
    if a.allow_two_phase:
        Tc = 0.0
    else:
        from cdft.lj_eos import critical_point
        Tc = critical_point({'sigma': sigma, 'epsilon': eps})[0]
    if a.mu_sampling == 'coex' and not Tc:
        from cdft.lj_eos import critical_point
        Tc = critical_point({'sigma': sigma, 'epsilon': eps})[0]
    wcells = max(1, int(round(a.freeze_width*sigma/dz)))
    k = 0
    for T in a.temps:
        if T/eps < 0.7:
            print(f'warning: T* = {T/eps:.3f} < 0.7, below the MBWR range of the base functional')
        if a.mu_sampling == 'coex' and T < Tc:
            cs = CoexState(sigma, eps, T)
            coex[f'{T:g}'] = dict(rho_v_star=cs.rho_v*sigma**3, rho_l_star=cs.rho_l*sigma**3,
                                  rho_f_star=cs.rho_f*sigma**3, beta_mu_coex=cs.bmu_coex, dbmu_freeze=cs.d_f)
            print(f'T = {T:g} K (T* = {T/eps:.3f}): beta*mu_coex = {cs.bmu_coex:.4f}, rho* v/l = '
                  f'{cs.rho_v*sigma**3:.5f}/{cs.rho_l*sigma**3:.4f}, freezing rho* = {cs.rho_f*sigma**3:.4f} '
                  f'at d_f = {cs.d_f:.3f}')
            redraws = 0
            for _ in range(a.n_per_T):
                name = f'T{T:g}_{k:05d}'
                for _attempt in range(1000):
                    vext = random_planar_potential(z, Lz, T, rng, wall_prob=a.wall_prob, sigma=sigma)
                    bv = vext/T
                    hi = min(a.dbmu_range[1], cs.d_f-a.freeze_margin)
                    if a.freeze_cap == 'lda':
                        hi = min(hi, cs.d_f-a.freeze_margin+window_min_mean(bv, wcells))
                    if hi > a.dbmu_range[0]:
                        break
                    redraws += 1
                else:
                    raise RuntimeError(f'T = {T} K: no potential leaves room for beta*mu; widen --dbmu-range')
                d = rng.uniform(a.dbmu_range[0], hi)
                beta_mu = cs.bmu_coex+d
                rho_b = float(cs.density(np.array([d]))[0])
                lda = np.where(np.isfinite(bv), cs.density(np.where(np.isfinite(bv), d-bv, -50.0)), 0.0)
                vpath = out/'runs'/f'{name}.vext'
                np.savetxt(vpath, vext, fmt='%.10g')
                ipath = out/'runs'/f'{name}.init'
                np.savetxt(ipath, lda, fmt='%.8e')
                seed = int(rng.integers(1, 2**62))
                # branch 'lda' starts from the LDA profile (condensed wells); branch 'empty'
                # (name suffix 'a') from an empty box, the adsorption branch.  Both use the
                # same V_ext and mu, and the random stream does not depend on --branches.
                for branch in (('lda', 'empty') if a.branches == 'both' else (a.branches,)):
                    bname = name if branch == 'lda' else name+'a'
                    opath = out/'runs'/f'{bname}.txt'
                    start = f'init_profile={ipath}' if branch == 'lda' else 'init_rho=0'
                    bseed = seed if branch == 'lda' else seed % (2**62-1)+1
                    cmd = (f'{exe} sigma={sigma} epsilon={eps} T={T} Lx={Lxy} Ly={Lxy} Lz={Lz} nz={nz} '
                           f'beta_mu={beta_mu:.12g} rc={a.rc_sigma*sigma} vext={vpath} out={opath} '
                           f'seed={bseed} equil={a.equil} prod={a.prod} blocks={a.blocks} '
                           f'tail={int(not a.no_tail)} tail_update={a.tail_update} {start} '
                           f'order_every={a.order_every}')
                    commands.append(cmd)
                    manifest.append(dict(name=bname, T=T, rho_star_target=rho_b*sigma**3, beta_mu=beta_mu,
                                         dbmu=d, dbmu_max=hi, lda_max_rho_star=float(lda.max()*sigma**3),
                                         start=branch))
                k += 1
            print(f'  {a.n_per_T} samples, {redraws} potentials redrawn (no room below freezing)')
            continue
        intervals, c = stable_rho_star_intervals(sigma, eps, T, *a.rho_star_range, a.binodal_margin, Tc)
        if c is not None:
            coex[f'{T:g}'] = dict(rho_v_star=c[0], rho_l_star=c[1])
            print(f'T = {T:g} K (T* = {T/eps:.3f} < Tc* = {Tc/eps:.3f}): MBWR binodal '
                  f'rho* = {c[0]:.4f} / {c[1]:.4f}; rho* drawn from '
                  + ' U '.join(f'[{x:.4f}, {y:.4f}]' for x, y in intervals))
        for _ in range(a.n_per_T):
            name = f'T{T:g}_{k:05d}'
            rho_star = draw(rng, intervals)
            rho_b = rho_star/sigma**3
            beta_mu = mbwr_beta_mu(sigma, eps, T, rho_b)
            vext = random_planar_potential(z, Lz, T, rng, wall_prob=a.wall_prob, sigma=sigma)
            vpath = out/'runs'/f'{name}.vext'
            np.savetxt(vpath, vext, fmt='%.10g')
            opath = out/'runs'/f'{name}.txt'
            seed = int(rng.integers(1, 2**62))
            # liquid-like targets start dense: from an empty box a state between
            # coexistence and the vapour spinodal stays a supersaturated vapour
            init_rho = rho_b if rho_star > a.init_dense_above else 0.0
            cmd = (f'{exe} sigma={sigma} epsilon={eps} T={T} Lx={Lxy} Ly={Lxy} Lz={Lz} nz={nz} '
                   f'beta_mu={beta_mu:.12g} rc={a.rc_sigma*sigma} vext={vpath} out={opath} '
                   f'seed={seed} equil={a.equil} prod={a.prod} blocks={a.blocks} '
                   f'tail={int(not a.no_tail)} tail_update={a.tail_update} init_rho={init_rho:.10g} '
                   f'order_every={a.order_every}')
            commands.append(cmd)
            manifest.append(dict(name=name, T=T, rho_star_target=rho_star, beta_mu=beta_mu))
            k += 1
    (out/'commands.txt').write_text('\n'.join(commands)+'\n')
    (out/'manifest.json').write_text(json.dumps(dict(
        sigma=sigma, epsilon=eps, Lz=Lz, Lxy=Lxy, nz=nz, rc=a.rc_sigma*sigma,
        rho_star_range=a.rho_star_range, allow_two_phase=a.allow_two_phase,
        binodal_margin=a.binodal_margin, Tc_mbwr=Tc or None, coexistence=coex,
        mu_sampling=a.mu_sampling, branches=a.branches, dbmu_range=a.dbmu_range, freeze_width=a.freeze_width,
        freeze_margin=a.freeze_margin,
        samples=manifest), indent=1))
    print(f'{len(commands)} runs prepared in {out} (Lz = {Lz:.4g} A, nz = {nz}, dz = {dz:.4g} A)')
    return commands


def run(commands, jobs):
    def one(cmd):
        r = subprocess.run(cmd.split(), capture_output=True, text=True)
        if r.returncode:
            print('FAILED:', cmd, '\n', r.stderr)
        return r.returncode
    with ThreadPoolExecutor(jobs) as ex:
        codes = list(ex.map(one, commands))
    print(f'{codes.count(0)}/{len(codes)} runs finished')


def collect(a):
    out = Path(a.out)
    n = 0
    targets = {}
    if (out/'manifest.json').exists():
        man = json.loads((out/'manifest.json').read_text())
        targets = {m['name']: m['rho_star_target']/man['sigma']**3 for m in man['samples']}
    rej_dir = out/'rejected'
    reasons = {}
    for txt in sorted((out/'runs').glob('*.txt')):
        meta = parse_header(txt)
        if 'N_mean' not in meta:
            continue
        d = np.loadtxt(txt)
        z, rho, rho_err, vext = d.T[:4]
        extra = {}
        if d.shape[1] > 4:
            extra['solid'] = d[:, 4]
        why = []
        if 'solid_max' in meta:
            extra['solid_max'] = float(meta['solid_max'])
            extra['solid_frac'] = float(meta['solid_frac'])
            if extra['solid_max'] > a.max_solid:
                why.append(f"solid_max = {extra['solid_max']:.3f} > {a.max_solid}")
        if 'N_blocks' in meta:
            nb = np.array(meta['N_blocks'].split(), dtype=float)
            extra['N_blocks'] = nb
            h = len(nb)//2
            m1, m2 = nb[:h].mean(), nb[h:].mean()
            se = np.sqrt(nb[:h].var(ddof=1)/h+nb[h:].var(ddof=1)/(len(nb)-h))
            if abs(m2-m1) > a.max_jump*max(se, 1e-12) and abs(m2-m1) > 0.01*max(m1, m2, 1.0):
                why.append(f'N jumps between halves of production: {m1:.1f} -> {m2:.1f} ({abs(m2-m1)/se:.1f} s.e.)')
        dest = out
        if why:
            rej_dir.mkdir(exist_ok=True)
            dest = rej_dir
            reasons[txt.stem] = why
        np.savez(dest/(txt.stem+'.npz'), z=z, rho=rho, rho_err=rho_err, vext=vext, **extra,
                 T=float(meta['T']), beta_mu=float(meta['beta_mu']),
                 sigma=float(meta['sigma']), epsilon=float(meta['epsilon']),
                 Lx=float(meta['Lx']), Ly=float(meta['Ly']), Lz=float(meta['Lz']),
                 nz=int(meta['nz']), rc=float(meta['rc']), tail=int(meta['tail']),
                 N_mean=float(meta['N_mean']), N_err=float(meta['N_err']),
                 rho_b=targets.get(txt.stem, np.nan))   # bulk density that set beta_mu (MBWR)
        n += 0 if why else 1
    if reasons:
        (rej_dir/'reasons.json').write_text(json.dumps(reasons, indent=1))
    print(f'{n} profiles written to {out}/*.npz, {len(reasons)} rejected to {rej_dir}/ (see reasons.json)')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', nargs='?', default='run', choices=['run', 'prepare', 'collect'])
    p.add_argument('--sigma', type=float, required=True, help='LJ sigma (A)')
    p.add_argument('--epsilon', type=float, required=True, help='LJ epsilon/kB (K)')
    p.add_argument('--temps', type=float, nargs='+', default=[])
    p.add_argument('--n-per-T', type=int, default=50)
    p.add_argument('--rho-star-range', type=float, nargs=2, default=[0.02, 0.8],
                   help='target bulk densities rho*sigma^3 used to set beta*mu')
    p.add_argument('--binodal-margin', type=float, default=0.01,
                   help='below Tc, keep rho* this far outside the MBWR coexistence densities')
    p.add_argument('--mu-sampling', default='rho', choices=['rho', 'coex'],
                   help='rho: draw a target bulk density (default); coex: draw beta*mu relative to '
                        'coexistence, below freezing in the LDA (for low T, see the module docstring)')
    p.add_argument('--dbmu-range', type=float, nargs=2, default=[-1.5, 1.0],
                   help='coex mode: range of beta*mu - beta*mu_coex (the top is also capped by freezing)')
    p.add_argument('--freeze-cap', default='bulk', choices=['bulk', 'lda'],
                   help='coex mode: bulk caps beta*mu at bulk freezing only (default; frozen profiles are '
                        'detected and rejected); lda also caps it so that no --freeze-width region of '
                        'V_ext freezes in the LDA (too strict at low T: it ignores the interface cost)')
    p.add_argument('--freeze-width', type=float, default=2.0,
                   help='coex mode: width (sigma) of the regions checked against freezing in the LDA')
    p.add_argument('--freeze-margin', type=float, default=0.0,
                   help='coex mode: keep the LDA this much (in beta*mu) below freezing')
    p.add_argument('--branches', default='lda', choices=['lda', 'empty', 'both'],
                   help="coex mode: start from the LDA profile ('lda'), from an empty box ('empty', "
                        "names end in 'a': the adsorption branch) or run both.  Below T* ~ 0.75 the "
                        "two can stay in different states (capillary hysteresis); both are valid "
                        "c1 training data")
    p.add_argument('--order-every', type=int, default=500, help='cycles between crystal-order samples')
    p.add_argument('--max-solid', type=float, default=0.1,
                   help='collect: reject profiles with a sigma-wide window more solid-like than this')
    p.add_argument('--max-jump', type=float, default=6.0,
                   help='collect: reject profiles whose N changes between the halves of production '
                        'by more than this many standard errors (and > 1 %%)')
    p.add_argument('--init-dense-above', type=float, default=0.31,
                   help='targets with rho* above this (default ~ MBWR rho_c*) start from a lattice at rho_b '
                        'instead of an empty box')
    p.add_argument('--allow-two-phase', action='store_true',
                   help='draw rho* uniformly over --rho-star-range even inside the binodal (old behaviour)')
    p.add_argument('--Lz-sigma', type=float, default=20.0)
    p.add_argument('--Lxy-sigma', type=float, default=8.0)
    p.add_argument('--dz-sigma', type=float, default=0.05, help='grid spacing if --nz is not given')
    p.add_argument('--nz', type=int, default=0, help='grid points (must equal the dft1d points)')
    p.add_argument('--rc-sigma', type=float, default=3.0)
    p.add_argument('--no-tail', action='store_true', help='truncated LJ, no long-range correction')
    p.add_argument('--tail-update', type=int, default=50)
    p.add_argument('--wall-prob', type=float, default=0.5)
    p.add_argument('--equil', type=int, default=20000)
    p.add_argument('--prod', type=int, default=200000)
    p.add_argument('--blocks', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--jobs', type=int, default=os.cpu_count())
    p.add_argument('--exe', default=str(HERE/'gcmc_planar'))
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)

    if a.mode in ('run', 'prepare'):
        if not a.temps:
            p.error('--temps is required to prepare runs')
        if not Path(a.exe).exists():
            p.error(f'{a.exe} not found; build it with: gcc -O3 -march=native -o gcmc_planar gcmc_planar.c -lm')
        commands = prepare(a)
        if a.mode == 'run':
            run(commands, a.jobs)
            collect(a)
    else:
        collect(a)


if __name__ == '__main__':
    main()
