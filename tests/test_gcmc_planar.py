"""Checks of tools/gcmc_planar (run: python tests/test_gcmc_planar.py).

Builds the C program, then
  * ideal gas (epsilon = 0) in a random V_ext: c1 = ln rho + beta V - beta mu = 0;
  * bulk LJ with the planar tail correction: density at the MBWR chemical
    potential equals the MBWR density;
  * crystal detector: an fcc crystal at T* = 0.7 is solid-like, the liquid next
    to it in the phase diagram is not;
  * coexistence-relative sampling: stable-branch densities and freezing line.
Takes about a minute on one core.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/'tools'/'gcmc_planar'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOL))

from cdft.neural import random_planar_potential  # noqa: E402
from generate_gcmc_data import CoexState, freezing_rho_star, mbwr_beta_mu, parse_header  # noqa: E402

SIGMA, EPS = 3.73, 148.0


def build():
    exe = TOOL/'gcmc_planar'
    subprocess.run(['gcc', '-O3', '-march=native', '-o', str(exe), str(TOOL/'gcmc_planar.c'), '-lm'],
                   check=True)
    return exe


def run(exe, tmp, vext, **kw):
    vpath, opath = Path(tmp)/'v.txt', Path(tmp)/'o.txt'
    np.savetxt(vpath, vext)
    args = [str(exe)]+[f'{k}={v}' for k, v in kw.items()]+[f'vext={vpath}', f'out={opath}']
    subprocess.run(args, check=True)
    return np.loadtxt(opath), parse_header(opath)


def test_ideal_gas():
    exe = build()
    T, Lz, nz = 200.0, 20*SIGMA, 400
    z = (np.arange(nz)+0.5)*Lz/nz
    v = random_planar_potential(z, Lz, T, np.random.default_rng(3), wall_prob=1.0, sigma=SIGMA)
    bm = np.log(2e-5)
    with tempfile.TemporaryDirectory() as tmp:
        d, _ = run(exe, tmp, v, sigma=SIGMA, epsilon=0, T=T, Lx=8*SIGMA, Ly=8*SIGMA, Lz=Lz, nz=nz,
                   beta_mu=bm, rc=3, tail=0, seed=5, equil=2000, prod=100000)
    rho, err = d[:, 1], d[:, 2]
    assert np.all(rho[~np.isfinite(v)] == 0.0)
    ok = np.isfinite(v) & (rho > 0)
    c1 = np.log(rho[ok])+v[ok]/T-bm
    s = err[ok]/rho[ok]
    assert abs(np.average(c1, weights=1/s**2)) < 0.02
    assert np.mean((c1/s)**2) < 2.0


def test_bulk_lj_matches_mbwr():
    exe = build()
    T, rho_star, nz = 300.0, 0.6, 100
    bm = mbwr_beta_mu(SIGMA, EPS, T, rho_star/SIGMA**3)
    Lx, Lz = 7*SIGMA, 8*SIGMA
    with tempfile.TemporaryDirectory() as tmp:
        _, m = run(exe, tmp, np.zeros(nz), sigma=SIGMA, epsilon=EPS, T=T, Lx=Lx, Ly=Lx, Lz=Lz,
                   nz=nz, beta_mu=bm, seed=7, equil=3000, prod=12000)
    vol = Lx*Lx*Lz
    r, e = float(m['N_mean'])/vol*SIGMA**3, float(m['N_err'])/vol*SIGMA**3
    assert abs(r-rho_star) < max(4*e, 0.006), (r, e)


def test_crystal_detector():
    exe = build()
    T = 0.7*EPS
    a = float(np.cbrt(4/0.96))*SIGMA
    L = 5*a                                     # commensurate with the fcc lattice
    with tempfile.TemporaryDirectory() as tmp:
        _, m = run(exe, tmp, np.zeros(100), sigma=SIGMA, epsilon=EPS, T=T, Lx=L, Ly=L, Lz=L, nz=100,
                   beta_mu=mbwr_beta_mu(SIGMA, EPS, T, 0.87/SIGMA**3), seed=3, equil=200, prod=1000,
                   init_rho=repr(0.96/SIGMA**3), init_lattice='fcc', order_every=50)
    assert float(m['solid_frac']) > 0.9, m['solid_frac']
    with tempfile.TemporaryDirectory() as tmp:
        _, m = run(exe, tmp, np.zeros(100), sigma=SIGMA, epsilon=EPS, T=T, Lx=7*SIGMA, Ly=7*SIGMA,
                   Lz=8*SIGMA, nz=100, beta_mu=mbwr_beta_mu(SIGMA, EPS, T, 0.85/SIGMA**3), seed=3,
                   equil=1000, prod=3000, init_rho=repr(0.85/SIGMA**3), order_every=50)
    assert float(m['N_mean'])/(49*8) > 0.8, m['N_mean']           # stayed liquid
    assert float(m['solid_max']) < 0.05, m['solid_max']


def test_coex_state():
    assert abs(freezing_rho_star(0.687)-0.850) < 0.005          # triple point, Agrawal & Kofke
    cs = CoexState(SIGMA, EPS, 0.8*EPS)
    s3 = SIGMA**3
    assert abs(cs.density(np.array([-1e-9]))[0]-cs.rho_v) < 1e-6*cs.rho_v
    assert abs(cs.density(np.array([1e-9]))[0]-cs.rho_l) < 1e-6*cs.rho_l
    d = np.array([-2.0, -0.5, 0.5, 1.5])
    r = cs.density(d)
    back = np.array([mbwr_beta_mu(SIGMA, EPS, 0.8*EPS, x) for x in r])-cs.bmu_coex
    assert np.allclose(back, d, atol=1e-4), back      # table interpolation
    assert r[0] < cs.rho_v < cs.rho_l < r[2] < cs.rho_f and abs(cs.rho_f*s3-0.875) < 0.002


if __name__ == '__main__':
    test_ideal_gas()
    test_bulk_lj_matches_mbwr()
    test_crystal_detector()
    test_coex_state()
    print('all tests passed')
