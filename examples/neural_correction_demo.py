"""Teacher-student test of the neural correction training pipeline (planar, CPU).

This is a PIPELINE test, not physics: the "teacher" is the same LJS functional with
two deliberate changes (exact LJ attraction kernel instead of the two-Yukawa fit,
Thol EOS instead of Johnson in the WDA term). The student is the standard LJS
functional plus the neural correction. If training works, the student must move
towards the teacher on profiles it never saw. For the real project, replace the
teacher profiles by GCMC profiles (same dict format, see cdft.neural.load_profile).

Run: python examples/neural_correction_demo.py
"""

import time
import numpy as np
import torch

from cdft.dft1d import dft_core as core1d, lj_att_ft
from cdft.lj_eos import lj_eos
from cdft.lj_eos_thol import lj_eos as lj_eos_thol
from cdft.neural import (NeuralCorrection, neural_dft1d, random_planar_potential,
                         profile_loss, bulk_c_hat, ensure_eos)

torch.set_default_dtype(torch.float64)
torch.manual_seed(1)
rng = np.random.default_rng(1)

params = {'sigma': 3.73, 'epsilon': 148.0}       # methane-like LJ
sig = params['sigma']
temps = [180.0, 240.0, 300.0]                     # T* = 1.22, 1.62, 2.03
L, N = 20*sig, 400
n_train, n_test = 16, 4
modes = list(range(1, 25))


def make_teacher(T):
    t = neural_dft1d(params, T, L, N, 'cpu')      # no network: plain LJS + kmag/lanczos
    t.ulj_hat = torch.tensor(lj_att_ft(t.kmag.numpy(), sig, params['epsilon']))*t.lanczos
    t.ulj_hat_T_r = (t.ulj_hat/t.T).unsqueeze(-1)  # used by the analytic derivative
    return t


def solve(dft, rho_b, vext, thol=False, net_off=False):
    dft.initial_condition(torch.tensor([rho_b]), torch.tensor(vext), potential_cutoff=50.0)
    if thol:
        dft.eos = lj_eos_thol(params, dft.T)
    saved = getattr(dft, 'net', None)
    if net_off:
        dft.net = None
    try:
        dft.equilibrium_density_profile(torch.tensor([rho_b]), fmt='ASWB', solver='anderson',
                                        anderson_mmax=10, anderson_damping=0.05,
                                        tol=1e-9, max_it=4000)
        ok = bool(np.isfinite(float(dft.error)) and float(dft.error) < 1e-8)
    except Exception:
        ok = False
    dft.net = saved
    return ok, dft.rho.detach().clone(), float(dft.mu)


# --- 1. teacher data -------------------------------------------------------
t0 = time.time()
data = {T: {'train': [], 'test': []} for T in temps}
for T in temps:
    teacher = make_teacher(T)
    z = teacher.z.numpy()
    attempts = 0
    while len(data[T]['train'])+len(data[T]['test']) < n_train+n_test and attempts < 200:
        attempts += 1
        rho_b = rng.uniform(0.02, 0.55)/sig**3
        vext = random_planar_potential(z, L, T, rng, sigma=sig)
        ok, rho, beta_mu = solve(teacher, rho_b, vext, thol=True)
        if not ok:
            continue
        s = dict(rho=rho, vext=torch.tensor(np.nan_to_num(vext, posinf=1e30)),
                 beta_mu=beta_mu, rho_b=rho_b, vext_raw=vext)
        key = 'train' if len(data[T]['train']) < n_train else 'test'
        data[T][key].append(s)
print(f'teacher profiles generated in {time.time()-t0:.0f} s')

c_ref = {}
for T in temps:
    teacher = make_teacher(T)
    teacher.eos = lj_eos_thol(params, T)
    c_ref[T] = [(rb, bulk_c_hat(teacher, rb, modes)[1].detach())
                for rb in np.array([0.1, 0.3, 0.5])/sig**3]

# --- 2. student --------------------------------------------------------------
net = NeuralCorrection(hidden=(32, 32))
students = {T: ensure_eos(neural_dft1d(params, T, L, N, 'cpu', net=net)) for T in temps}


def total_loss(split='train', w_pair=1e-6):
    lp = sum(profile_loss(students[T], data[T][split]) for T in temps)/len(temps)
    lc = 0.0
    if w_pair > 0:
        for T in temps:
            for rb, cr in c_ref[T]:
                _, c = bulk_c_hat(students[T], rb, modes, create_graph=True)
                lc = lc+((c-cr)**2).mean()
    return lp, lc


lp0, _ = total_loss('test', w_pair=0)
print(f'c1 MSE on test profiles before training: {float(lp0):.3e}')

opt = torch.optim.Adam(net.parameters(), lr=3e-3)
t0 = time.time()
for epoch in range(150):
    opt.zero_grad()
    lp, lc = total_loss('train')
    loss = lp+1e-6*lc
    loss.backward()
    opt.step()
    if epoch % 25 == 0:
        print(f'epoch {epoch:4d}  c1 MSE {float(lp):.3e}  pair term {float(lc):.3e}')
print(f'training took {time.time()-t0:.0f} s')

lp1, _ = total_loss('test', w_pair=0)
print(f'c1 MSE on test profiles after training: {float(lp1):.3e}  (was {float(lp0):.3e})')

# --- 3. self-consistent density profiles on unseen potentials ---------------
err_base, err_nn = [], []
for T in temps:
    s_dft = students[T]
    for s in data[T]['test']:
        ok0, rho_base, _ = solve(s_dft, s['rho_b'], s['vext_raw'], net_off=True)
        ok1, rho_nn, _ = solve(s_dft, s['rho_b'], s['vext_raw'])
        if ok0 and ok1:
            m = s['rho'] > 1e-8
            err_base.append(float(((rho_base-s['rho'])[m]).abs().mean()/s['rho'][m].mean()))
            err_nn.append(float(((rho_nn-s['rho'])[m]).abs().mean()/s['rho'][m].mean()))
print(f'mean relative density error vs teacher: baseline {np.mean(err_base):.3e}, '
      f'with neural correction {np.mean(err_nn):.3e}  ({len(err_nn)} test profiles)')
