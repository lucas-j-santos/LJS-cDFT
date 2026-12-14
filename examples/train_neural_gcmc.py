"""Train the neural correction (cdft.neural) on GCMC density profiles.

Data: .npz files from tools/gcmc_planar/generate_gcmc_data.py (keys z, rho,
rho_err, vext, T, beta_mu, rho_b, sigma, epsilon, Lz, nz). All files must share
sigma, epsilon, Lz and nz; the planar DFT grid is built from them.

Loss (local learning of c1, Sammueller et al., PNAS 2023): for each profile,
    c1_ref(z)   = ln rho_MC(z) + beta V_ext(z) - beta mu
    c1_model(z) = -delta beta F_ex / delta rho  at rho = rho_MC   (base + network)
and the loss is the weighted mean of (c1_model - c1_ref)^2 over the points
where rho_MC > --rho-min and beta V_ext < --vmax. No DFT is solved in training.
With --weighting noise (default) each point has weight 1/(s^2 + s0^2), where
s = rho_err/rho is the GCMC standard error of ln rho and s0 = --noise-floor.

Optional bulk term (--bulk-weight > 0): keeps the bulk excess chemical
potential of the full functional equal to the MBWR value, which the base
functional reproduces exactly; i.e. the network is asked not to change bulk
thermodynamics.

At the end, --check N solves the base and the trained DFT for N validation
profiles (same V_ext, same mu) and compares with GCMC.

Several --data folders are merged (e.g. the rho*-sampled set and the low-T
set made with --mu-sampling coex); they must share sigma, epsilon, Lz and nz.
Profiles that generate_gcmc_data.py rejected (frozen, phase change) are in
<folder>/rejected/ and are not read.

Example
-------
  python examples/train_neural_gcmc.py --data data/gcmc data/gcmc_lowT --out neural_gcmc.pt \
      --epochs 300 --device cuda --check 8
"""

import argparse
import glob
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cdft.neural import NeuralCorrection, neural_dft1d, ensure_eos, c1_model  # noqa: E402

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_dataset(folders, device):
    if isinstance(folders, (str, Path)):
        folders = [folders]
    files = []
    for folder in folders:
        found = sorted(glob.glob(str(Path(folder)/'*.npz')))
        if not found:
            raise SystemExit(f'no .npz files in {folder}')
        files += found
    samples, meta = [], None
    for f in files:
        d = np.load(f)
        m = dict(sigma=float(d['sigma']), epsilon=float(d['epsilon']),
                 Lz=float(d['Lz']), nz=int(d['nz']))
        if meta is None:
            meta = m
        elif any(not math.isclose(meta[k], m[k], rel_tol=1e-9) for k in m):
            raise SystemExit(f'{f}: sigma/epsilon/Lz/nz differ from the first file')
        rho = d['rho']
        err = d['rho_err'] if 'rho_err' in d.files else np.zeros_like(rho)
        vext = np.nan_to_num(d['vext'], posinf=1e30)
        samples.append(dict(
            name=(Path(f).parent.name+'/' if len(folders) > 1 else '')+Path(f).stem, T=float(d['T']), beta_mu=float(d['beta_mu']),
            rho_b=float(d['rho_b']) if 'rho_b' in d.files else float('nan'),
            rho=torch.tensor(rho, device=device),
            rho_err=torch.tensor(err, device=device),
            vext=torch.tensor(vext, device=device)))
    return samples, meta


def prepare_targets(samples, rho_min, vmax, weighting, s0):
    """c1_ref, mask and weights per sample (fixed during training)."""
    for s in samples:
        rho, T = s['rho'], s['T']
        mask = (rho > rho_min) & (s['vext']/T < vmax)
        c1 = torch.zeros_like(rho)
        c1[mask] = torch.log(rho[mask])+s['vext'][mask]/T-s['beta_mu']
        if weighting == 'noise':
            sd = torch.zeros_like(rho)
            sd[mask] = s['rho_err'][mask]/rho[mask]
            w = 1.0/(sd**2+s0**2)
        else:
            sd = torch.zeros_like(rho)
            w = torch.ones_like(rho)
        w = w*mask
        s.update(c1_ref=c1, mask=mask, w=w, noise_var=sd**2)
    return samples


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def c1_loss(samples, dfts, fmt, create_graph=True):
    """Weighted mean squared c1 error over the samples (one number)."""
    num, den = 0.0, 0.0
    for s in samples:
        c = c1_model(dfts[s['T']], s['rho'], fmt, create_graph=create_graph)
        r = torch.where(s['mask'], c-s['c1_ref'], torch.zeros_like(c))
        num = num+(s['w']*r*r).sum()
        den = den+s['w'].sum()
    return num/den


def noise_floor(samples):
    """Value of the c1 loss for a perfect model, from the GCMC errors alone."""
    num = sum(float((s['w']*s['noise_var']).sum()) for s in samples)
    den = sum(float(s['w'].sum()) for s in samples)
    return num/den


def bulk_loss(dfts, rho_list, fmt):
    """Mean squared deviation of beta*mu_ex(bulk) from the MBWR value."""
    errs = []
    for dft in dfts.values():
        ensure_eos(dft)
        for rb in rho_list:
            r = torch.tensor(float(rb), requires_grad=True, device=dft.device)
            dft.rho = r*torch.ones(dft.shape, device=dft.device)
            dft.helmholtz_functional(fmt)
            f = dft.F_ex/float(dft.system_size)
            mu = torch.autograd.grad(f, r, create_graph=True)[0]
            ref = dft.eos.chemical_potential(torch.tensor([float(rb)], device=dft.device).clone())
            errs.append(mu-ref.squeeze())
    return (torch.stack(errs)**2).mean()


# ---------------------------------------------------------------------------
# DFT check against GCMC
# ---------------------------------------------------------------------------

def solve(dft, s, fmt, use_net):
    saved = dft.net
    dft.net = saved if use_net else None
    rb = torch.tensor([s['rho_b']], device=dft.device)
    # FIRE first: at low T (strong attractive wells, states near coexistence) Anderson
    # mixing can stall or diverge where FIRE converges; Anderson is the fallback.
    ok, rho = False, None
    try:
        for solver, kw in (('fire', dict(alpha0=0.2, dt=0.02, max_it=20000)),
                           ('anderson', dict(anderson_mmax=10, anderson_damping=0.05, max_it=20000))):
            try:
                dft.initial_condition(rb, s['vext'].clone(), potential_cutoff=50.0)
                dft.equilibrium_density_profile(rb, fmt=fmt, solver=solver, tol=1e-9, **kw)
            except Exception as exc:                # noqa: BLE001
                print(f'  {s["name"]}: {solver} failed ({exc})')
                continue
            if np.isfinite(float(dft.error)) and float(dft.error) < 1e-7:
                ok, rho = True, dft.rho.detach().clone()
                break
    finally:
        dft.net = saved
    return ok, rho


def check_profiles(samples, dfts, fmt, n):
    print(f'\nDFT vs GCMC on {n} validation profiles (rho in 1/A^3; N per area in 1/A^2):')
    print(f'  {"profile":>14} {"T":>6} {"N_MC":>9} {"N_base":>9} {"N_neural":>9} '
          f'{"rms base":>10} {"rms neural":>11}')
    for s in samples[:n]:
        if not np.isfinite(s['rho_b']):
            print(f'  {s["name"]}: no rho_b in the file, skipped')
            continue
        dft = dfts[s['T']]
        dz = dft.cell_size
        res = {}
        for tag, use in (('base', False), ('neural', True)):
            ok, rho = solve(dft, s, fmt, use)
            res[tag] = (ok, rho)
        valid = s['vext']/s['T'] < 50

        def stats(tag):
            ok, rho = res[tag]
            if not ok:
                return float('nan'), float('nan')
            d = (rho-s['rho'])[valid]
            return float(rho[valid].sum()*dz), float(torch.sqrt((d*d).mean()))
        Nmc = float(s['rho'][valid].sum()*dz)
        Nb, eb = stats('base')
        Nn, en = stats('neural')
        print(f'  {s["name"]:>14} {s["T"]:6.1f} {Nmc:9.4f} {Nb:9.4f} {Nn:9.4f} {eb:10.2e} {en:11.2e}')


# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, nargs='+',
                   help='folder(s) with the GCMC .npz files (e.g. data/gcmc data/gcmc_lowT)')
    p.add_argument('--out', default='neural_gcmc.pt', help='checkpoint (best validation loss)')
    p.add_argument('--fmt', default='ASWB', choices=['ASWB', 'WB'])
    p.add_argument('--radii', type=float, nargs='+', default=[1.0, 1.5, 2.0, 2.5, 3.0],
                   help='ball radii in units of the BH diameter (n3, radius 0.5, is always an input)')
    p.add_argument('--hidden', type=int, nargs='+', default=[128, 128, 128])
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--batch', type=int, default=8, help='profiles per optimiser step')
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--weight-decay', type=float, default=0.0)
    p.add_argument('--patience', type=int, default=60, help='early stop after this many epochs without improvement')
    p.add_argument('--val-frac', type=float, default=0.15)
    p.add_argument('--rho-min', type=float, default=1e-6, help='1/A^3; points below are ignored')
    p.add_argument('--vmax', type=float, default=30.0, help='points with beta*V_ext above are ignored')
    p.add_argument('--weighting', default='noise', choices=['noise', 'none'])
    p.add_argument('--noise-floor', type=float, default=0.02, help='s0 in the weights 1/(s^2+s0^2)')
    p.add_argument('--bulk-weight', type=float, default=0.1)
    p.add_argument('--bulk-rho-star', type=float, nargs='+',
                   default=[0.05, 0.15, 0.3, 0.45, 0.6, 0.7, 0.8])
    p.add_argument('--check', type=int, default=0, help='solve the DFT for this many validation profiles')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    samples, meta = load_dataset(a.data, a.device)
    samples = prepare_targets(samples, a.rho_min, a.vmax, a.weighting, a.noise_floor)
    order = rng.permutation(len(samples))
    n_val = max(1, int(round(a.val_frac*len(samples))))
    val = [samples[i] for i in order[:n_val]]
    train = [samples[i] for i in order[n_val:]]
    temps = sorted({s['T'] for s in samples})
    params = {'sigma': meta['sigma'], 'epsilon': meta['epsilon']}
    sigma = meta['sigma']
    print(f'{len(train)} training / {len(val)} validation profiles, T = {temps} K, '
          f'Lz = {meta["Lz"]:.4g} A, nz = {meta["nz"]}, device = {a.device}')
    low = [T for T in temps if T/meta['epsilon'] < 0.7]
    if low:
        print(f'warning: T* < 0.7 for T = {low}: below the MBWR range of the base functional')

    net = NeuralCorrection(radii=tuple(a.radii), hidden=tuple(a.hidden)).to(a.device)
    dfts = {T: ensure_eos(neural_dft1d(params, T, meta['Lz'], meta['nz'], a.device, net=net))
            for T in temps}
    rho_bulk = [r/sigma**3 for r in a.bulk_rho_star]

    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(5, a.patience//3))

    def evaluate():
        lt = float(c1_loss(train, dfts, a.fmt, create_graph=False))
        lv = float(c1_loss(val, dfts, a.fmt, create_graph=False))
        lb = float(bulk_loss(dfts, rho_bulk, a.fmt).detach()) if a.bulk_weight > 0 else 0.0
        return lt, lv, lb

    lt, lv, lb = evaluate()
    print(f'noise floor (perfect model): train {noise_floor(train):.4g}, val {noise_floor(val):.4g}')
    print(f'epoch    0  base functional: c1 train {lt:.4g}  val {lv:.4g}  bulk {lb:.3g}')
    best, best_epoch, history = lv, 0, [(0, lt, lv, lb)]
    save = lambda ep: torch.save(dict(  # noqa: E731
        state_dict=net.state_dict(), radii=tuple(a.radii), hidden=tuple(a.hidden),
        sigma=meta['sigma'], epsilon=meta['epsilon'], Lz=meta['Lz'], nz=meta['nz'],
        temps=temps, fmt=a.fmt, epoch=ep, val_loss=best, history=history,
        args=vars(a)), a.out)
    save(0)

    t0 = time.time()
    for epoch in range(1, a.epochs+1):
        perm = rng.permutation(len(train))
        for b0 in range(0, len(train), a.batch):
            batch = [train[i] for i in perm[b0:b0+a.batch]]
            loss = c1_loss(batch, dfts, a.fmt)
            if a.bulk_weight > 0:
                loss = loss+a.bulk_weight*bulk_loss(dfts, rho_bulk, a.fmt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        lt, lv, lb = evaluate()
        history.append((epoch, lt, lv, lb))
        sched.step(lv)
        if lv < best:
            best, best_epoch = lv, epoch
            save(epoch)
        if epoch % 10 == 0 or epoch == 1:
            print(f'epoch {epoch:4d}  c1 train {lt:.4g}  val {lv:.4g}  bulk {lb:.3g}  '
                  f'lr {opt.param_groups[0]["lr"]:.1e}  ({time.time()-t0:.0f} s)')
        if epoch-best_epoch >= a.patience:
            print(f'early stop at epoch {epoch}')
            break
    print(f'best validation c1 loss {best:.4g} at epoch {best_epoch}; saved to {a.out}')

    if a.check > 0:
        net.load_state_dict(torch.load(a.out, weights_only=False)['state_dict'])
        with torch.no_grad():
            check_profiles(val, dfts, a.fmt, a.check)


def load_trained(path, device='cpu'):
    """Rebuild the trained network from a checkpoint, e.g. for neural_dft3d:

        net, ck = load_trained('neural_gcmc.pt')
        dft = neural_dft3d(params, T, size, angles, points, 'cuda', net=net.to('cuda'))
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    net = NeuralCorrection(radii=ck['radii'], hidden=ck['hidden']).to(device)
    net.load_state_dict(ck['state_dict'])
    return net, ck


if __name__ == '__main__':
    main()
