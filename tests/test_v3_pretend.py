"""The pretended GPU and the budget that is counted on it."""
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from aerofno.v3 import budget
from aerofno.v3.dynamics import Core
from aerofno.v3.evaluate import score
from aerofno.v3.pretend import Meter, pretended_gpu
from aerofno.v3.train import prepare


def test_it_behaves_like_a_device_and_computes_on_the_host():
    x = torch.randn(4, 6, generator=torch.Generator().manual_seed(0))
    with pretended_gpu():
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        y = x.to('cuda:0')
        assert y.device.type == 'cuda' and y.is_cuda and not (x @ x.T).is_cuda
        assert torch.equal((y @ y.T).cpu(), x @ x.T)
        for mixed in (lambda: y + x, lambda: torch.cat((y, x)), lambda: y @ x.T, lambda: y.mul_(x)):
            with pytest.raises(RuntimeError, match='host'):
                mixed()
        # Numbers and indices of the host are allowed, as on a real device.
        assert torch.equal((2 * y + torch.tensor(1.)).cpu(), 2 * x + 1)
        for index in ([2, 0], torch.tensor([2, 0]), np.array([2, 0])):
            assert torch.equal(y[..., index].cpu(), x[..., [2, 0]])
        y[:, [1, 3]] = y[:, [3, 1]]
        assert torch.equal(y.cpu()[:, [1, 3]], x[:, [3, 1]])
        assert y.tolist() == y.cpu().tolist() and float(y.sum()) == float(y.cpu().sum())
    assert not isinstance(torch.tensor([1.], device='cpu'), type(y))


def test_products_in_an_autocast_region_are_those_of_the_host():
    rng = torch.Generator().manual_seed(1)
    x, w, k = torch.randn(3, 5, 8, 8, generator=rng), torch.randn(8, 4, generator=rng), torch.randn(2, 5, 3, 3, generator=rng)

    def products(x, w, k, device):
        w = w.clone().requires_grad_()
        with torch.autocast(device, torch.bfloat16):
            out = [x @ w, F.linear(x, w.T), F.conv2d(x, k), torch.einsum('bchw,wd->bchd', x, w), x.softmax(-1)]
        sum(v.float().square().sum() for v in out).backward()
        return [*out, w.grad]
    here = products(x, w, k, 'cpu')
    with pretended_gpu():
        there = products(*(v.to('cuda:0') for v in (x, w, k)), 'cuda')
        assert [v.dtype for v in there] == [torch.bfloat16] * 4 + [torch.float32] * 2
        there = [v.cpu() for v in there]
    for a, b in zip(here[:4], there):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(here[-1], there[-1], rtol=1e-2, atol=1e-2)


@pytest.fixture
def usual_precision():
    before = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before


def test_tf32_rounds_products_but_not_those_of_the_core(usual_precision):
    rng = torch.Generator().manual_seed(2)
    lat = (np.arange(16) + .5) * 180 / 16 - 90
    core = Core(lat, 32, np.zeros((16, 32)), 10, 1800)
    # Air at rest, with a wave in the temperature that sets it in motion.
    levels = torch.tensor([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000.])
    height = 287.05 * 280 * (1000 / levels).log()[:, None, None].expand(13, 16, 32)
    wave = torch.cos(torch.deg2rad(torch.from_numpy(lat)))[:, None] * torch.cos(2 * torch.pi * torch.arange(32) / 16)
    state = torch.zeros(1, 83, 16, 32)
    state[:, 0], state[:, 1], state[:, 5:18], state[:, 57:70] = 280, 1e5, 280 + 5 * wave.float(), height
    x = torch.randn(64, 64, generator=rng)
    with torch.no_grad():
        here, product = core(state), x @ x.T
        with pretended_gpu():
            prepare('cuda:0', tf32=True)
            there, rounded = core.to('cuda:0')(state.to('cuda:0')).cpu(), (x.to('cuda:0') @ x.to('cuda:0').T).cpu()
            assert torch.backends.cuda.matmul.allow_tf32
    assert not torch.equal(rounded, product)
    torch.testing.assert_close(rounded, product, rtol=0, atol=.05)
    assert (here - state).abs().amax((0, 2, 3))[1] > 10  # The pressure has changed.
    torch.testing.assert_close(there, here, rtol=2e-6, atol=1e-6)


def test_the_scores_do_not_depend_on_the_device(tiny):
    net, data, cfg = tiny
    settings = dict(cfg['forecast'], members=4, member_batch=2)
    here = score(net.eval(), data, [1, 2], [12, 36], settings)
    with pretended_gpu():
        there = score(net.to('cuda:0'), data, [1, 2], [12, 36], settings)
    # Pressure can come out exactly right: float32 rounds changes below 0.004 Pa away.
    assert (here.crps >= 0).all() and (here.crps > 0).mean() > .5 and here.rank.sum() > 0
    for field in (*here.FIELDS, 'rank'):
        np.testing.assert_allclose(getattr(there, field), getattr(here, field), rtol=1e-4, atol=1e-9)


def test_the_meter_counts_what_is_alive_and_the_products():
    meter = Meter()
    with pretended_gpu('meta', meter):
        a = torch.zeros(1024, 256, device='cuda:0')
        assert meter.live == meter.peak == 2**20
        b = (a.T @ a).sum()
        assert meter.live == 2**20 + 512 and meter.peak >= 2**20 + 2**18
        assert meter.work == 2 * 1024 * 256 * 256
        c = a[:10]  # A view takes no memory.
        assert meter.live == 2**20 + 512
        del a, b, c
        assert meter.live == 0
        meter.reset()
        assert meter.peak == meter.work == 0
        assert torch.zeros(2, device='cuda:0').any()  # Every question has the answer yes.


def test_the_budget_grows_with_the_batch_and_falls_with_recomputation(tiny):
    _, _, cfg = tiny
    a, t = cfg['architecture'], cfg['training']
    a.update(trunk='dense', width=32, hidden=64, core_truncation=3, core_step=3600, local_components=3, local_passes=1,
             propagator_modes=4, mesh=dict(cells=4, channels=2, heads=2, blocks=1))
    stage = dict(steps=1, updates=10, batch=2, members=1, checkpoint=False)
    t.update(curriculum=[stage, dict(stage, batch=4), dict(stage, batch=4, checkpoint=True), dict(stage, steps=2, members=2),
                         dict(stage, steps=4, members=2), dict(stage, steps=9, members=2)], detach_every=2, dropout=.1, average=.9)
    result = budget.measure(cfg, 9, 16)
    small, large, again, two, four, nine = result['stages']
    assert 0 < result['network'] < result['between_updates'] < small['peak'] < large['peak']
    assert again['peak'] < large['peak'] and again['work'] > large['work'] > 1.9 * small['work']
    # A long rollout costs one more window of two steps after another.
    assert two['peak'] < four['peak'] == nine['peak']
    assert nine['work'] == pytest.approx(four['work'] + 2.5 * (four['work'] - two['work']))
