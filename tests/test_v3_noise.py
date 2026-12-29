"""Properties of the spherical noise fields and of their memory between forecast steps."""
import math

import numpy as np
import pytest
import torch

from aerofno.v3.noise import Memory, SphereNoise, Stream


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        yield


def centered(h):
    return (np.arange(h) + .5) * 180 / h - 90


def test_fields_have_unit_variance_at_every_latitude_and_prescribed_length():
    field = SphereNoise(centered(16), 32, 12, [4000., 1500., 0.])
    x = field(field.white(4000))
    assert x.shape == (4000, 3, 16, 32)
    variance = x.var(0)
    assert (variance.mean(-1) - 1).abs().max() < .08
    # Independent fields, and longer correlation for the longer length scale.
    assert torch.corrcoef(x[:, :, 8, 0].T).fill_diagonal_(0).abs().max() < .06
    lag = [(x[:, k, 8] * x[:, k, 8].roll(2, -1)).mean().item() for k in range(3)]
    assert lag[0] > lag[1] > lag[2] and lag[0] > .7
    # Gaussian correlation exp(-d^2 / 2 L^2) at one grid step on the equator.
    step = math.tau * 6371 / 32 * math.cos(math.radians(5.625))
    near = (x[:, 0, 8] * x[:, 0, 8].roll(1, -1)).mean().item()
    assert near == pytest.approx(math.exp(-.5 * (step / 4000) ** 2), abs=.05)


def test_poles_hold_one_value_and_members_follow_their_own_generator():
    field = SphereNoise(np.linspace(-90, 90, 9), 16, 6, [2000., 0.])
    generators = [torch.Generator().manual_seed(s) for s in (1, 2, 3)]
    x = field(field.white(generators))
    assert x[:, :, [0, -1]].std(-1).max() < 1e-6 and x[:, :, 4].std(-1).min() > .1
    alone = field(field.white([torch.Generator().manual_seed(2)]))
    torch.testing.assert_close(alone[0], x[1])
    for bad in (dict(degree=8), dict(degree=0), dict(lengths_km=[]), dict(lengths_km=[-1.])):
        with pytest.raises(ValueError):
            SphereNoise(**dict(dict(lat=np.linspace(-90, 90, 9), width=16, degree=6, lengths_km=[0.]), **bad))


def test_memory_factor_is_causal_variance_preserving_and_stationary():
    memory = Memory(3, 4)
    with torch.no_grad():
        memory.white.copy_(torch.tensor([-2., 0., 3.]))
        memory.residue.normal_()
    factor = memory(12).double()
    assert factor.shape == (3, 12, 12) and not factor.triu(1).any()
    torch.testing.assert_close(factor.square().sum(-1), torch.ones(3, 12, dtype=torch.float64), atol=1e-6, rtol=0)
    gamma = memory.white.sigmoid().double()
    # The innovation variance of every step is at least the white fraction.
    assert (factor.diagonal(dim1=-2, dim2=-1) >= gamma.sqrt()[:, None] - 1e-5).all()
    # Stationary: the covariance depends only on the lag, and a shorter window is a prefix.
    covariance = factor @ factor.transpose(-1, -2)
    kappa = memory.covariance(12)
    for lag in range(12):
        torch.testing.assert_close(covariance.diagonal(lag, -2, -1),
                                   kappa[:, lag:lag+1].expand(-1, 12-lag), atol=1e-5, rtol=0)
    torch.testing.assert_close(memory(5).double(), factor[:, :5, :5], atol=1e-6, rtol=0)
    assert torch.linalg.cond(factor).max() < 1e3
    torch.testing.assert_close(memory(1), torch.ones(3, 1, 1))


def test_closed_form_covariance_matches_the_summed_impulse_response():
    memory = Memory(1, 3)
    with torch.no_grad():
        memory.residue.copy_(torch.tensor([[.3, -.4, 1.]]))
        memory.white.fill_(-.5)
        rate = memory.decay.double().exp()
        pole = torch.polar((-.5 * rate).exp(), memory.frequency.double())
        share = memory.residue.double().softmax(-1)[0]
        gamma = memory.white.double().sigmoid().item()
        kernel = torch.stack([(share * (pole ** j).real).sum() for j in range(4000)])
        kernel = kernel / kernel.square().sum().sqrt()
        response = torch.cat((torch.tensor([math.sqrt(gamma)], dtype=torch.float64), math.sqrt(1 - gamma) * kernel))
        brute = torch.stack([(response[:3000] * response[lag:3000+lag]).sum() for lag in range(7)])
        torch.testing.assert_close(memory.covariance(7)[0], brute, atol=1e-9, rtol=0)


def test_white_fraction_one_gives_independent_steps_and_modes_get_gradients():
    memory = Memory(2, 3)
    with torch.no_grad():
        memory.white.fill_(40.)
    assert (memory(6) - torch.eye(6)).abs().max() < .05
    with torch.no_grad():
        memory.white.zero_()
    memory(6)[:, 3:].square().mean().backward()
    for p in memory.parameters():
        assert p.grad is not None and p.grad.isfinite().all()
    assert memory.decay.grad.abs().sum() > 0 and memory.frequency.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        memory(0)


def test_stream_reproduces_the_lagged_correlation_between_steps():
    class Net:
        field = SphereNoise(centered(8), 16, 3, [3000., 0.])
        memory = Memory(2, 2)
        grain, chance, shape = 0, 0, (8, 16)

    with torch.no_grad():
        Net.memory.white.copy_(torch.tensor([-1.5, 1.]))
    stream = Stream(Net, 3000, 3, torch.Generator().manual_seed(9))
    steps = [stream.next() for _ in range(3)]
    kappa = Net.memory.covariance(3)
    for k in range(2):
        for a, b in ((0, 1), (1, 2), (0, 2)):
            got = (steps[a][:, k] * steps[b][:, k]).mean().item()
            assert got == pytest.approx(kappa[k, b-a].item(), abs=.03)
        assert steps[2][:, k].var().item() == pytest.approx(1., abs=.05)
    with pytest.raises(ValueError):
        stream.next()


def test_stream_gives_every_cell_grains_of_its_own_after_the_fields():
    class Net:
        field = SphereNoise(centered(8), 16, 3, [3000., 0.])
        memory = Memory(2, 2)
        grain, chance, shape = 0, 0, (8, 16)

    class Grainy(Net):
        grain = 3

    smooth = Stream(Net, 2000, 2, torch.Generator().manual_seed(4)).next()
    stream = Stream(Grainy, 2000, 2, torch.Generator().manual_seed(4))
    first, second = stream.next(), stream.next()
    assert first.shape == (2000, 5, 8, 16)
    # The fields are those of a network without grain. The grains follow them.
    torch.testing.assert_close(first[:, :2], smooth)
    grains = first[:, 2:]
    assert grains.var(0).mean().item() == pytest.approx(1., abs=.03)
    # White in space, between the grains and from step to step, unlike the smooth field beside them.
    assert abs((grains * grains.roll(1, -1)).mean().item()) < .02
    assert abs((grains[:, 0] * grains[:, 1]).mean().item()) < .02
    assert abs((grains * second[:, 2:]).mean().item()) < .02
    assert (first[:, 0] * first[:, 0].roll(1, -1)).mean().item() > .5
    # Every member follows its own generator, whatever the batch.
    seeds = lambda: [torch.Generator().manual_seed(s) for s in (1, 2, 3)]
    together = Stream(Grainy, seeds(), 1).next()
    alone = Stream(Grainy, seeds()[1:2], 1).next()
    torch.testing.assert_close(alone[0], together[1])
