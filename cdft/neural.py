"""Neural weighted-density correction to the LJS functional.

The excess Helmholtz free energy is written as

    F_exc[rho] = F_FMT[rho] + F_MF[rho] + F_WDA[rho] + F_NN[rho],

    F_NN[rho]  = sum_r  rho_avg(r) * g_theta( n3(r), eta_1(r), ..., eta_K(r), eps/T ) * dV,

where n3 is the FMT packing fraction, eta_k = (pi d^3/6) * <rho>_{R_k} are packing
fractions of ball averages of the density with radii R_k = f_k * d (d = BH diameter),
rho_avg is the ball average with the first radius, and g_theta is a small MLP.

Design choices (see the project notes for the reasoning):

* Only scalar, rotationally invariant weighted densities are fed to the network, so
  the same network works on the 1D (planar) and on the 3D grids. Planar data can
  therefore be used for training and the result applied to MOF unit cells.
* F_NN is an explicit free energy: Omega, Maxwell constructions and W(N) follow
  directly, and the one-body direct correlation c1 = -dF/drho comes from autograd.
* The last layer is initialised to zero, so an untrained network reproduces the
  baseline functional exactly (Delta-learning).

Training targets implemented here:

* ``profile_loss``: local learning of c1 on inhomogeneous reference profiles
  (Sammueller et al., PNAS 2023), c1_ref = ln rho + beta*Vext - beta*mu.
* ``bulk_pair_loss``: pair-correlation matching (Dijkman et al., PRL 2025). The bulk
  direct correlation c^(k) of the *whole* functional is obtained exactly, per Fourier
  mode, from the second derivative of F along rho_b + eps*cos(2 pi k z).
* ``bulk_eos_loss``: excess chemical potential / pressure of the uniform fluid.

Units follow LJS-cDFT: lengths in Angstrom, densities in 1/Angstrom^3, energies in
Kelvin (V/k_B), free energies in k_B T, frequencies k in cycles/Angstrom.
"""

import numpy as np
import torch
import torch.nn as nn

from .dft1d import dft_core as _core1d
from .dft3d import dft_core as _core3d
from .lj_eos import lj_eos

torch.set_default_dtype(torch.float64)
pi = np.pi
kB = 1.380649e-23


# ---------------------------------------------------------------------------
# Weight functions and network
# ---------------------------------------------------------------------------

def ball_kernel_hat(kmag, radius):
    """Fourier transform of the normalised ball 3/(4 pi R^3) Theta(R - r).

    kmag in cycles/length (as stored by the dft cores), radius in the same length.
    """
    x = 2.0*pi*kmag*radius
    small = x < 1e-4
    xs = torch.where(small, torch.ones_like(x), x)
    val = 3.0*(torch.sin(xs)-xs*torch.cos(xs))/xs**3
    return torch.where(small, 1.0-x*x/10.0, val)


class NeuralCorrection(nn.Module):
    """g_theta(n3, eta_1..eta_K, eps/T) -> excess free energy per particle (k_B T).

    radii: ball radii in units of the BH diameter d; the first one also defines
    the prefactor density rho_avg (radius 1.0 d is the existing rhobar of LJS-cDFT).
    """

    def __init__(self, radii=(1.0, 1.5, 2.0, 2.5), hidden=(64, 64, 64), activation=nn.SiLU):
        super().__init__()
        self.radii = tuple(float(r) for r in radii)
        layers = []
        n_in = 2+len(self.radii)
        for h in hidden:
            layers += [nn.Linear(n_in, h), activation()]
            n_in = h
        last = nn.Linear(n_in, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.mlp = nn.Sequential(*layers).double()

    def forward(self, n3, etas, inv_tstar):
        x = torch.stack([n3, *etas, inv_tstar*torch.ones_like(n3)], dim=-1)
        return self.mlp(x).squeeze(-1)


class _NeuralMixin:
    """Adds F_NN to a dft core.

    The cores compute dF_ex/drho in closed form by default (analytic_derivative=True),
    which knows nothing about F_NN; helmholtz_functional_derivative below adds the
    network's part by autograd, so the solvers see the full functional either way.
    """

    net = None

    def attach_network(self, net):
        self.net = net
        self._nn_w = [ball_kernel_hat(self.kmag, f*self.d)*self.lanczos for f in net.radii]
        self._nn_pf = pi*self.d**3/6.0
        return self

    def _dV(self):
        return self.cell_volume if hasattr(self, 'cell_volume') else self.cell_size

    def _neural_F(self, rho):
        """F_NN[rho] in k_B T (per unit area in 1D)."""
        rho_hat = torch.fft.rfftn(rho)
        n3 = torch.fft.irfftn(rho_hat*self.w3_hat, s=self.shape).clamp(max=self.n3_max)
        avgs = [torch.fft.irfftn(rho_hat*w, s=self.shape).clamp(min=0.0) for w in self._nn_w]
        etas = [a*self._nn_pf for a in avgs]
        inv_t = torch.as_tensor(self.epsilon/self.T, device=rho.device)
        g = self.net(n3, etas, inv_t)
        return (avgs[0]*g).sum()*self._dV()

    def neural_free_energy(self):
        return self._neural_F(self.rho)

    def helmholtz_functional(self, fmt):
        self._core.helmholtz_functional(self, fmt)
        if self.net is not None:
            self.F_nn = self.neural_free_energy()
            self.F_ex = self.F_ex+self.F_nn

    def helmholtz_functional_derivative(self, fmt):
        # analytic_derivative=False: the core differentiates helmholtz_functional
        # (overridden above), so F_NN is already included
        self._core.helmholtz_functional_derivative(self, fmt)
        if self.net is None or not self.analytic_derivative:
            return
        with torch.enable_grad():
            rho = self.rho.detach().requires_grad_(True)
            g = torch.autograd.grad(self._neural_F(rho), rho)[0]
        self.dF_ex = self.dF_ex+g.detach()/self._dV()


class neural_dft1d(_NeuralMixin, _core1d):
    """Planar LJS functional + neural correction (training and slit tests)."""

    _core = _core1d

    def __init__(self, parameters, temperature, system_size, points, device, net=None,
                 **kwargs):
        _core1d.__init__(self, parameters, temperature, system_size, points, device, **kwargs)
        if self.geometry != 'planar':
            raise NotImplementedError('neural_dft1d supports the planar geometry only')
        # |k| and Lanczos factor of the planar rfft grid (same as dft1d.weight_functions)
        k = np.fft.rfftfreq(self.npoints, d=self.cell_size)
        kcut = (self.npoints//2+1)/self.system_size
        self.kmag = torch.tensor(k, device=device)
        self.lanczos = torch.tensor(np.sinc(k/kcut), device=device)
        if net is not None:
            self.attach_network(net)


class neural_dft3d(_NeuralMixin, _core3d):
    """3D LJS functional + neural correction (MOF unit cells, supercells)."""

    _core = _core3d

    def __init__(self, parameters, temperature, system_size, angles, points, device, net=None,
                 **kwargs):
        _core3d.__init__(self, parameters, temperature, system_size, angles, points, device,
                         **kwargs)
        if net is not None:
            self.attach_network(net)


# ---------------------------------------------------------------------------
# Thermodynamic helpers
# ---------------------------------------------------------------------------

def beta_mu_from_fugacity(f_pa, T):
    """beta*mu in the LJS-cDFT convention (Lambda = 1 Angstrom): ln(beta f), f in Pa."""
    return float(np.log(f_pa/(kB*T)*1e-30))


def _cell(dft):
    """Grid-cell volume (3D) or length (planar 1D)."""
    return dft.cell_volume if hasattr(dft, 'cell_volume') else dft.cell_size


def ensure_eos(dft):
    """The WDA term needs dft.eos; initial_condition sets it, training objects may not."""
    if not hasattr(dft, 'eos'):
        dft.eos = lj_eos(dft.parameters, dft.T, device=dft.device)
    return dft


def c1_model(dft, rho, fmt='ASWB', create_graph=True):
    """-delta F_exc / delta rho at the given profile (graph kept w.r.t. the network)."""
    ensure_eos(dft)
    rho = rho.detach().clone().requires_grad_(True)
    dft.rho = rho
    dft.helmholtz_functional(fmt)
    dF = torch.autograd.grad(dft.F_ex, rho, create_graph=create_graph)[0]
    return -dF/_cell(dft)


def c1_reference(rho, vext_kelvin, T, beta_mu):
    """c1 = ln rho + beta V_ext - beta mu (Sammueller et al. 2023, Eq. 1)."""
    return torch.log(rho)+vext_kelvin/T-beta_mu


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def profile_loss(dft, samples, fmt='ASWB', rho_min=1e-7, vmax=30.0):
    """Mean squared c1 error over a list of reference profiles on dft's grid.

    samples: iterable of dicts with tensors 'rho' (1/A^3), 'vext' (K) and float
    'beta_mu'. Points with rho < rho_min or beta*V > vmax are ignored (c1 is
    undefined or pure noise there, e.g. inside framework atoms).
    """
    total, count = 0.0, 0
    for s in samples:
        rho = s['rho']
        c1m = c1_model(dft, rho, fmt)
        c1r = c1_reference(rho, s['vext'], dft.T, s['beta_mu'])
        mask = (rho > rho_min) & (s['vext']/dft.T < vmax)
        total = total+((c1m-c1r)[mask]**2).sum()
        count += int(mask.sum())
    return total/max(count, 1)


def bulk_c_hat(dft1d, rho_b, modes, fmt='ASWB', create_graph=False):
    """Bulk direct correlation c^(k) of the full functional, k = m / L.

    Uses F[rho_b + eps cos(2 pi m z / L)] = F0 + eps^2 (L/4) F2^(k) per unit area, so
    c^(k) = -F2^(k) = -(2/L) d^2F/d eps^2. Exact for the discretised functional.
    Returns (k, c_hat) with c_hat in A^3.
    """
    ensure_eos(dft1d)
    L = float(dft1d.system_size)
    z = dft1d.z
    out = []
    for m in modes:
        eps = torch.zeros((), requires_grad=True)
        dft1d.rho = rho_b+eps*torch.cos(2.0*pi*m*z/L)
        dft1d.helmholtz_functional(fmt)
        g1 = torch.autograd.grad(dft1d.F_ex, eps, create_graph=True)[0]
        g2 = torch.autograd.grad(g1, eps, create_graph=create_graph)[0]
        out.append(-2.0*g2/L)
    k = torch.tensor([m/L for m in modes])
    return k, torch.stack(out)


def c_hat_from_rdf(r, g, rho_b, k):
    """Reference c^(k) from a bulk g(r) via Ornstein-Zernike, k in cycles/A.

    h^(q) = 4 pi int r^2 h(r) sin(qr)/(qr) dr,  c^ = h^/(1 + rho h^),  q = 2 pi k.
    g(r) should extend to where h ~ 0; truncate/smooth noisy tails before use.
    """
    r = np.asarray(r, float)
    h = np.asarray(g, float)-1.0
    q = 2.0*pi*np.asarray(k, float)[:, None]
    hq = 4.0*pi*np.trapezoid(r**2*h*np.sinc(q*r/pi), r, axis=1)
    return torch.tensor(hq/(1.0+rho_b*hq))


def bulk_pair_loss(dft1d, rho_b, modes, c_ref, fmt='ASWB'):
    _, c = bulk_c_hat(dft1d, rho_b, modes, fmt, create_graph=True)
    return ((c-c_ref)**2).mean()


def bulk_excess(dft1d, rho_b, fmt='ASWB', create_graph=True):
    """Excess free energy density, beta*mu_ex and beta*P_ex of the uniform fluid."""
    ensure_eos(dft1d)
    r = torch.tensor(float(rho_b), requires_grad=True)
    dft1d.rho = r*torch.ones(dft1d.shape)
    dft1d.helmholtz_functional(fmt)
    f = dft1d.F_ex/float(dft1d.system_size)
    mu = torch.autograd.grad(f, r, create_graph=create_graph)[0]
    return f, mu, r*mu-f


def bulk_eos_loss(dft1d, rho_list, mu_ex_ref, fmt='ASWB'):
    err = [bulk_excess(dft1d, rb, fmt)[1]-mr for rb, mr in zip(rho_list, mu_ex_ref)]
    return (torch.stack(err)**2).mean()


# ---------------------------------------------------------------------------
# Training-data helpers
# ---------------------------------------------------------------------------

def random_planar_potential(z, L, T, rng, wall_prob=0.5, sigma=1.0):
    """Randomised planar V_ext(z) in Kelvin, following Sammueller et al. (PNAS 2023).

    Four Fourier modes with amplitudes ~ N(0, 2.5) k_BT, up to five linear segments
    with end values ~ N(0, 4) k_BT, and optional hard walls of width 1-3 sigma.
    Use it to generate the external potentials for the GCMC runs.
    """
    z = np.asarray(z)
    v = np.zeros_like(z)
    for n in range(1, 5):
        v += rng.normal(0.0, np.sqrt(2.5))*np.sin(2*pi*n*z/L+rng.uniform(0, 2*pi))
    for _ in range(rng.integers(0, 6)):
        z1, z2 = np.sort(rng.uniform(0, L, 2))
        v1, v2 = rng.normal(0.0, 2.0, 2)
        seg = (z > z1) & (z < z2)
        v[seg] += v1+(v2-v1)*(z[seg]-z1)/(z2-z1)
    if rng.uniform() < wall_prob:
        xw = rng.uniform(1.0, 3.0)*sigma
        v[(z < xw/2) | (z > L-xw/2)] = np.inf
    return v*T


def save_profile(path, z, rho, vext_kelvin, T, beta_mu):
    np.savez(path, z=z, rho=rho, vext=vext_kelvin, T=T, beta_mu=beta_mu)


def load_profile(path, device='cpu'):
    d = np.load(path)
    return dict(rho=torch.tensor(d['rho'], device=device),
                vext=torch.tensor(np.nan_to_num(d['vext'], posinf=1e30), device=device),
                T=float(d['T']), beta_mu=float(d['beta_mu']))
