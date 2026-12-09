"""Convolutions of radially symmetric fields with radially symmetric weights,
for one-dimensional cDFT in spherical and cylindrical geometry.

Both transforms share one interface, so a functional is written once for the
two geometries (see dft1d.dft_core):

    spec, c = tr.forward(f)          # f (..., N) -> spectrum of f - c, c = f[..., -1:]
    n = tr.inverse(spec*w, c*w0)     # n = f (x) w,  w = w_hat(tr.k), w0 = w_hat(0)
    nv = tr.grad(spec*w)             # radial component of -grad(f (x) w)
    g = tr.inverse(tr.div(v)*w)      # div(v e_r) (x) w, for a radial vector field v

w_hat(k) is the 3D Fourier transform of the weight, as a function of |k|
(the same expressions used in planar geometry). In spherical geometry the
convolution is in 3D; in cylindrical geometry the fields do not depend on the
axial coordinate and only the k_z = 0 plane of w_hat is used.

The fields are sampled at the cell centres r_j = (j+1/2) dr, j = 0..N-1, of
[0, L]. As in Stierle et al., "Guide to efficient solution of PC-SAFT
classical density functional theory in various coordinate systems using fast
Fourier and similar transforms" (SI, sections III-IV), each field is split as f = (f - c) + c with c its value at the last grid
point: the transform acts on f - c, which vanishes at the outer boundary, and
the constant c is convolved exactly (c w_hat(0)). The fluid beyond L is
therefore seen as uniform, with the boundary value of each field. The outer
part of the grid (a few times the range of the weights) should be bulk-like.

-grad and div are adjoint (integration by parts), so a term of the energy
in nv = -grad(rho (x) w) contributes div(dPhi/dnv) (x) w to the functional
derivative: the curved-geometry form of the +i k w_hat of planar geometry.
"""
import numpy as np
import torch
from scipy.special import j0, j1, jn_zeros

pi = np.pi


class spherical_transform():
    """3D convolutions of spherically symmetric fields.

    The 3D Fourier transform of a radial f is the sine transform of r f(r).
    With u = r f odd-extended to [0, 2L) (u(2L-r) = -u(r)), the 1D FFT of u
    gives that sine transform on k_m = m/(2L) (DST-II/DST-III pair of
    Stierle et al.), and r (f (x) w)(r) is the 1D convolution of u with the
    planar kernel of w_hat. Costs one real FFT of length 2N per transform.
    """

    def __init__(self, points, system_size, device):

        self.N = int(points)
        self.L = float(system_size)
        self.dr = self.L/self.N
        self.n_fft = 2*self.N

        r = (np.arange(self.N)+0.5)*self.dr
        self.k = np.fft.rfftfreq(self.n_fft, d=self.dr)  # 0..N/(2L)
        self.kcut = (self.N+1)/(2.0*self.L)              # Lanczos: M = N+1

        kvec = 2.0*pi*self.k
        kvec[-1] = 0.0           # Nyquist bin: the odd kernel has no fixed sign
        self.r = torch.tensor(r, device=device)
        self.kvec = torch.tensor(kvec, device=device)
        self.dV = 4.0*pi*self.r**2*self.dr

    def _odd(self, x):
        return torch.fft.rfft(torch.cat([x, -x.flip(-1)], dim=-1), dim=-1)

    def _even(self, x):
        return torch.fft.rfft(torch.cat([x, x.flip(-1)], dim=-1), dim=-1)

    def _back(self, spec):
        return torch.fft.irfft(spec, n=self.n_fft, dim=-1)[..., :self.N]

    def forward(self, f):
        c = f[..., -1:]
        return self._odd((f-c)*self.r), c

    def inverse(self, spec, c=None):
        f = self._back(spec)/self.r
        return f if c is None else f+c

    def grad(self, spec):
        # n = u/r  ->  -dn/dr = (u/r - u')/r
        u = self._back(spec)
        du = self._back(1j*self.kvec*spec)
        return (u/self.r-du)/self.r

    def div(self, v):
        # r div(v e_r) = (r v)' + v: odd extension of v plus the derivative
        # of the even extension of r v
        return self._odd(v)+1j*self.kvec*self._even(self.r*v)


class cylindrical_transform():
    """2D convolutions of axially symmetric fields (independent of z).

    Fourier-Bessel series on [0, L]: scalar fields in J0(a_m r/L) and radial
    vector fields in J1(a_m r/L), a_m the zeros of J0 (both families are
    orthogonal on [0, L] with weight r). J0(a r/L) is an eigenfunction of
    every radial 2D convolution, with eigenvalue w_hat(a/(2 pi L)), so the
    convolution of the series is exact; -d/dr J0 = (a/L) J1 and
    div(J1 e_r) = (a/L) J0 give the vector terms. The coefficients are the
    exact inverse of the collocation on the grid (N modes, N points), which
    makes the transform spectrally accurate on the equidistant grid.

    The matrices are dense: memory 4 N^2 doubles (128 MB for N = 2000) and
    O(N^2) work per transform; setup inverts two N x N matrices.
    """

    def __init__(self, points, system_size, device):

        self.N = int(points)
        self.L = float(system_size)
        self.dr = self.L/self.N

        r = (np.arange(self.N)+0.5)*self.dr
        a = jn_zeros(0, self.N+1)
        self.k = a[:self.N]/(2.0*pi*self.L)
        self.kcut = a[self.N]/(2.0*pi*self.L)            # first mode left out

        x = np.outer(r, a[:self.N]/self.L)
        B0 = j0(x)
        B1 = j1(x)
        T0 = np.linalg.inv(B0)
        T1 = np.linalg.inv(B1)

        # fields are row vectors (..., N): f @ M.T applies M
        self.T0t = torch.tensor(T0.T.copy(), device=device)
        self.T1t = torch.tensor(T1.T.copy(), device=device)
        self.B0t = torch.tensor(B0.T.copy(), device=device)
        self.B1t = torch.tensor(B1.T.copy(), device=device)
        self.a_L = torch.tensor(a[:self.N]/self.L, device=device)
        self.r = torch.tensor(r, device=device)
        self.dV = 2.0*pi*self.r*self.dr

    def forward(self, f):
        c = f[..., -1:]
        return (f-c)@self.T0t, c

    def inverse(self, spec, c=None):
        f = spec@self.B0t
        return f if c is None else f+c

    def grad(self, spec):
        return (spec*self.a_L)@self.B1t

    def div(self, v):
        return (v@self.T1t)*self.a_L


def radial_transform(geometry, points, system_size, device):
    if geometry == 'spherical':
        return spherical_transform(points, system_size, device)
    if geometry == 'cylindrical':
        return cylindrical_transform(points, system_size, device)
    raise ValueError("geometry must be 'planar', 'spherical' or 'cylindrical'")


class radial_convolution(torch.autograd.Function):
    """n_a = f (x) w_a (a = 0..A-1) and nv = -grad(f (x) w_iv), differentiable.

    The backward is the continuum adjoint used by the analytic derivatives:
    the gradient of an integral sum_j Phi_j dV_j with respect to f_j is
    dV_j sum_a [(dPhi/dn_a) (x) w_a]_j + dV_j [div(dPhi/dnv) (x) w_iv]_j,
    with the same boundary splitting as the forward. The transpose of the
    discrete operator is not used: in cylindrical geometry it is not
    self-adjoint under dV and gives spurious values at the axis, and in both
    geometries it would differentiate the boundary value c.

        n, nv = radial_convolution.apply(f, tr, W, W0, iv)
        f (N,), W (A, nk) = w_hat(tr.k), W0 (A, 1) = w_hat(0) -> n (A, N), nv (N,)
    """

    @staticmethod
    def forward(ctx, f, tr, W, W0, iv):
        spec, c = tr.forward(f)
        n = tr.inverse(spec*W, c*W0)
        nv = tr.grad(spec*W[iv])
        ctx.tr, ctx.iv = tr, iv
        ctx.save_for_backward(W, W0)
        return n, nv

    @staticmethod
    def backward(ctx, gn, gv):
        W, W0 = ctx.saved_tensors
        tr = ctx.tr
        spec, c = tr.forward(gn/tr.dV)
        acc = (spec*W).sum(dim=0)+tr.div(gv/tr.dV)*W[ctx.iv]
        g = tr.inverse(acc, (c*W0).sum(dim=0))*tr.dV
        return g, None, None, None, None
