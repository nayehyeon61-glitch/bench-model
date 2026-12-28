"""Isotropic noise on the sphere with a learned memory across forecast steps.

SphereNoise draws Gaussian fields in spherical harmonic space, as GenCast
does for its diffusion noise. Each field has unit variance at every grid
cell, a prescribed correlation length, and one value per geographic pole.

Memory correlates those fields between successive forecast steps. It is the
temporal operator of Dynamical State-Space Diffusion (Lee, Kim and Kang, ICLR
2027) applied along the forecast-step axis instead of along the frames of a
diffusion clip: damped oscillatory modes of a stable diagonal state-space
model define a stationary covariance, and its Cholesky factor maps white
draws to correlated ones. The factor is causal and invertible, and every
step keeps unit variance, so the network sees the same noise scale at all leads.
"""
import math

import torch
from torch import nn

from ..atlas_sphere import _RADIUS, _harmonics, _latitude


class SphereNoise(nn.Module):
    """K independent isotropic fields on [lat, lon], with no learned parameter.

    lengths_km gives one Gaussian correlation length per field. Zero selects
    a flat spectrum up to the truncation degree.
    """

    def __init__(self, lat, width, degree, lengths_km):
        super().__init__()
        phi = _latitude(lat, width)
        lengths = [float(v) for v in lengths_km]
        if type(degree) is not int or not 1 <= degree < width // 2 or degree >= len(phi):
            raise ValueError("Noise degree must be positive and resolved by the grid")
        if not lengths or any(not 0 <= v < math.inf for v in lengths):
            raise ValueError("Expected finite nonnegative correlation lengths in km")
        self.count, self.width, self.degree = len(lengths), width, degree
        basis, _ = _harmonics(phi, degree)
        ell = torch.arange(degree + 1, dtype=torch.float64)
        scale = torch.tensor(lengths, dtype=torch.float64)[:, None] * 1000 / _RADIUS
        power = torch.exp(-.5 * ell * (ell + 1) * scale.square())
        # The addition theorem gives the variance of a cell as sum_l C_l (2l+1) / 4 pi.
        power = power / (power * (2 * ell + 1) / (4 * math.pi)).sum(1, keepdim=True)
        amplitude = power.sqrt()[:, None, :].repeat(1, degree + 1, 1)
        amplitude[:, 1:] *= math.sqrt(.5)
        self.register_buffer("basis", basis.float(), persistent=False)
        self.register_buffer("amplitude", amplitude.float(), persistent=False)

    def white(self, members, generator=None):
        """Standard normal coefficients [N,K,m,l,2].

        members is either a count, drawn together from `generator` (the global
        one when None), or a list with one generator per member, which keeps
        each member reproducible whatever the batch size.
        """
        shape = (self.count, self.degree + 1, self.degree + 1, 2)
        device, dtype = self.basis.device, self.basis.dtype
        if isinstance(members, int):
            return torch.randn((members, *shape), generator=generator, device=device, dtype=dtype)
        return torch.stack([torch.randn(shape, generator=g, device=device, dtype=dtype) for g in members])

    def forward(self, coefficients):
        """Synthesize [N,K,H,W] fields from coefficients [N,K,m,l,2]."""
        if coefficients.shape[1:] != (self.count, self.degree + 1, self.degree + 1, 2):
            raise ValueError("Unexpected noise coefficient shape")
        scaled = coefficients * self.amplitude[..., None]
        # Order zero is real. Drop its unused imaginary draw.
        scaled = torch.cat((scaled[:, :, :1] * scaled.new_tensor([1., 0.]), scaled[:, :, 1:]), 2)
        parts = torch.einsum("nkmlr,mlh->nkhmr", scaled, self.basis)
        return torch.fft.irfft(torch.view_as_complex(parts.contiguous()), n=self.width, norm="forward")


class Memory(nn.Module):
    """Variance-preserving temporal mixing of the noise fields.

    P damped oscillators with poles q_n = exp(-a_n / 2 + i w_n) are shared by
    all fields. Field k weights them by softmax(residue[k]) and keeps a white
    fraction gamma_k = sigmoid(white[k]) of fresh noise per step. The impulse
    response is w_0 = sqrt(gamma), w_j = sqrt(1 - gamma) u_{j-1}, with u the
    normalized memory kernel sum_n r_n Re(q_n^j). forward(L) returns the
    Cholesky factor of the L-step stationary covariance of that process.
    """

    def __init__(self, fields, pairs):
        super().__init__()
        if type(fields) is not int or type(pairs) is not int or min(fields, pairs) < 1:
            raise ValueError("Expected positive numbers of fields and mode pairs")
        # Same spacing as the reference method. Nonzero frequencies are required,
        # because the gradient with respect to a frequency vanishes at zero.
        rates = torch.logspace(math.log10(.12), math.log10(3.), pairs) if pairs > 1 else torch.tensor([.6])
        self.decay = nn.Parameter(rates.log())
        self.frequency = nn.Parameter(math.pi * (torch.arange(pairs) + .5) / pairs)
        self.residue = nn.Parameter(torch.zeros(fields, pairs))
        self.white = nn.Parameter(torch.zeros(fields))

    def covariance(self, steps):
        """Autocovariance [K, steps] at lags 0..steps-1. Lag zero is exactly one."""
        rate = self.decay.double().clamp(-9, 3).exp()
        # One step is one lag, so frequencies above pi would alias.
        pole = torch.polar((-.5 * rate).exp(), self.frequency.double().clamp(0, math.pi))
        share = self.residue.double().softmax(-1).to(pole.dtype)
        gamma = self.white.double().sigmoid().clamp(.02, .999)[:, None]
        lags = torch.arange(steps, dtype=torch.float64, device=pole.device)
        powers = pole[None, :] ** lags[:, None]
        kernel = (share @ powers.T).real
        # sum_j Re(q_n^j) Re(q_m^(j+d)) = Re(q_m^d (1/(1-q_n q_m) + 1/(1-conj(q_n) q_m))) / 2
        pairs = 1 / (1 - pole[:, None] * pole[None, :]) + 1 / (1 - pole.conj()[:, None] * pole[None, :])
        overlap = .5 * torch.einsum("km,dm->kd", (share @ pairs) * share, powers).real
        norm = overlap[:, :1]
        colored = (1 - gamma) * overlap[:, 1:] / norm
        cross = (gamma * (1 - gamma)).sqrt() * kernel[:, :-1] / norm.sqrt()
        return torch.cat((torch.ones_like(norm), colored + cross), 1)

    def forward(self, steps):
        """Lower-triangular [K,L,L] factor with unit row norms."""
        if type(steps) is not int or steps < 1:
            raise ValueError("Expected a positive number of steps")
        kappa = self.covariance(steps)
        lag = (torch.arange(steps, device=kappa.device)[:, None] - torch.arange(steps, device=kappa.device)).abs()
        factor = torch.linalg.cholesky(kappa[:, lag] + 1e-9 * torch.eye(steps, dtype=kappa.dtype, device=kappa.device))
        return (factor / torch.linalg.vector_norm(factor, dim=-1, keepdim=True)).to(self.decay.dtype)


class Stream:
    """Noise for one rollout: call next() once per forecast step, in order.

    A network without memory gets independent fields at every step. A network
    with `grain` gets that many more channels after the fields, with a value
    of their own for every cell and step: chance at the scale of single
    cells, which no smooth field holds and which does not outlive a step.
    A network with a flow gets its `chance` channels after those, of the same
    kind: the flow carries them to a fine part inside the cells.
    """

    def __init__(self, net, members, steps, generator=None):
        self.field, self.memory = net.field, net.memory
        self.cells, self.shape = net.grain + net.chance, tuple(net.shape)
        self.members, self.generator, self.steps = members, generator, steps
        self.draws = []

    def _cells(self, like):
        shape = (self.cells, *self.shape)
        if isinstance(self.members, int):
            return torch.randn((self.members, *shape), generator=self.generator, device=like.device, dtype=like.dtype)
        return torch.stack([torch.randn(shape, generator=g, device=like.device, dtype=like.dtype)
                            for g in self.members])

    def _fields(self):
        step = len(self.draws) - 1
        if step == 0 or self.memory is None:
            return self.field(self.draws[step])
        # Rebuild the small factor at every step: a training rollout backpropagates
        # in several windows, and each one needs its own graph to the memory.
        weights = self.memory(self.steps)[:, step, :step + 1]
        return self.field(torch.einsum("ks,snkmlr->nkmlr", weights, torch.stack(self.draws)))

    def next(self):
        step = len(self.draws)
        if step >= self.steps:
            raise ValueError("The stream was created for fewer steps")
        self.draws.append(self.field.white(self.members, self.generator))
        fields = self._fields()
        return torch.cat((fields, self._cells(fields)), 1) if self.cells else fields
