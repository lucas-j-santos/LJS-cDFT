"""Consistency checks for cdft.neural (run: python tests/test_neural.py)."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdft.dft1d import dft_core as core1d
from cdft.neural import (NeuralCorrection, neural_dft1d, neural_dft3d, bulk_c_hat,
                         bulk_excess, c1_model, profile_loss, ensure_eos)

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)

params = {'sigma': 3.73, 'epsilon': 148.0}
T = 200.0
L, N = 60.0, 600


def randomise(net, scale=0.05):
    with torch.no_grad():
        for p in net.parameters():
            p.add_(scale*torch.randn_like(p))
    return net


def test_zero_init_is_baseline():
    net = NeuralCorrection()
    base = ensure_eos(core1d(params, T, L, N, 'cpu'))
    neu = ensure_eos(neural_dft1d(params, T, L, N, 'cpu', net=net))
    z = base.z
    rho = 0.01*(1.0+0.5*torch.sin(2*np.pi*z/L))
    cb = c1_model(base, rho, create_graph=False)
    cn = c1_model(neu, rho, create_graph=False)
    assert torch.allclose(cb, cn, atol=1e-12), (cb-cn).abs().max()
    print('zero-init reproduces baseline: max |dc1| =', float((cb-cn).abs().max()))


def test_1d_equals_3d_slab():
    net = randomise(NeuralCorrection())
    d1 = ensure_eos(neural_dft1d(params, T, L, N, 'cpu', net=net))
    size = np.array([8.0, 8.0, L])
    pts = np.array([4, 4, N])
    d3 = ensure_eos(neural_dft3d(params, T, size, None, pts, 'cpu', net=net))
    z = d1.z
    rho1 = 0.012*(1.0+0.6*torch.sin(2*np.pi*z/L)+0.2*torch.cos(6*np.pi*z/L))
    rho3 = rho1.expand(4, 4, N).clone()
    c1 = c1_model(d1, rho1, create_graph=False)
    c3 = c1_model(d3, rho3, create_graph=False)[0, 0]
    F1 = float(d1.F_nn)
    F3 = float(d3.F_nn)/(size[0]*size[1])
    err = float((c1-c3).abs().max())
    assert err < 1e-8 and abs(F1-F3) < 1e-8*max(1, abs(F1)), (err, F1, F3)
    print(f'1D vs 3D slab: max |dc1| = {err:.2e}, F_nn per area {F1:.6f} vs {F3:.6f}')


def test_bulk_c_hat_vs_compressibility():
    """1 - rho c^(k->0) must equal d(beta P)/d rho of the functional's own EOS."""
    # supercritical state (T* = 2.0) and a long box, so that k = 1/L is close to k -> 0
    d = ensure_eos(neural_dft1d(params, 300.0, 1500.0, 6000, 'cpu', net=randomise(NeuralCorrection())))
    rho_b = 0.35/params['sigma']**3
    _, c = bulk_c_hat(d, rho_b, [1], create_graph=False)
    h = 1e-6*rho_b
    _, _, p_hi = bulk_excess(d, rho_b+h, create_graph=False)
    _, _, p_lo = bulk_excess(d, rho_b-h, create_graph=False)
    dpdrho = 1.0+float(p_hi-p_lo)/(2*h)
    lhs = 1.0-rho_b*float(c[0])
    assert abs(lhs-dpdrho) < 1e-3*abs(dpdrho), (lhs, dpdrho)
    print(f'compressibility route: 1 - rho c(k->0) = {lhs:.5f}, dbetaP/drho = {dpdrho:.5f}')


def test_bulk_c_hat_finite_difference():
    d = ensure_eos(neural_dft1d(params, T, L, N, 'cpu', net=randomise(NeuralCorrection())))
    rho_b, m = 0.3/params['sigma']**3, 7
    _, c = bulk_c_hat(d, rho_b, [m], create_graph=False)
    z = d.z

    def F(e):
        d.rho = rho_b+e*torch.cos(2*np.pi*m*z/L)
        d.helmholtz_functional('ASWB')
        return float(d.F_ex)
    e = 1e-4*rho_b
    fd = -(2.0/L)*(F(e)-2*F(0.0)+F(-e))/e**2
    assert abs(fd-float(c[0])) < 1e-3*abs(fd), (fd, float(c[0]))
    print(f'c^(k) autograd {float(c[0]):.5f} vs finite difference {fd:.5f} A^3')


def test_gradients_flow():
    net = randomise(NeuralCorrection())
    d = ensure_eos(neural_dft1d(params, T, L, N, 'cpu', net=net))
    z = d.z
    rho = 0.01*(1.0+0.5*torch.sin(2*np.pi*z/L))
    sample = dict(rho=rho, vext=torch.zeros_like(rho), beta_mu=-5.0)
    loss = profile_loss(d, [sample])
    loss.backward()
    gnorm = sum(float(p.grad.norm()) for p in net.parameters())
    assert gnorm > 0
    print('profile loss backpropagates: |grad| =', gnorm)

def test_solver_derivative_includes_network():
    """The analytic core derivative plus the network's autograd part must equal
    the full autograd derivative, so the solvers see F_NN."""
    net = randomise(NeuralCorrection())
    da = ensure_eos(neural_dft1d(params, T, L, N, 'cpu', net=net))
    dn = ensure_eos(neural_dft1d(params, T, L, N, 'cpu', net=net, analytic_derivative=False))
    z = da.z
    rho = (0.4/params['sigma']**3)*(1.0+0.5*torch.cos(2*np.pi*3*z/L))
    for d in (da, dn):
        d.rho = rho.clone()
        d.helmholtz_functional_derivative('ASWB')
    assert torch.allclose(da.dF_ex, dn.dF_ex, rtol=1e-8, atol=1e-10)
    da.net = None
    da.rho = rho.clone()
    da.helmholtz_functional_derivative('ASWB')
    assert not torch.allclose(da.dF_ex, dn.dF_ex, rtol=1e-6, atol=1e-8)


if __name__ == '__main__':
    test_zero_init_is_baseline()
    test_1d_equals_3d_slab()
    test_bulk_c_hat_finite_difference()
    test_bulk_c_hat_vs_compressibility()
    test_gradients_flow()
    test_solver_derivative_includes_network()
    print('all tests passed')
