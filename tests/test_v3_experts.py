"""Offline contracts for V3 hierarchical expert dispatch."""
import pytest
import torch
from torch import nn

from aerofno.v3.experts import HierarchicalMoE


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(402)
        yield


def _oracle_mass(logits, k):
    ranks = logits.argsort(descending=True).argsort()
    return logits.masked_fill(ranks >= k, -torch.inf).softmax(-1)


def test_sparse_dispatch_matches_explicit_dense_sum_across_batch_seam():
    model = HierarchicalMoE(5, 8, 3, 4, 2, 2, 5).double()
    x = torch.randn(2, 3, 4, 5, dtype=torch.double)
    geo = torch.randn(3, 4, 12, dtype=torch.double).softmax(-1)
    lead = 7
    actual, aux = model(x, geo, lead)
    context = torch.cat((x, geo.expand(2, -1, -1, -1),
                         torch.full_like(x[..., :1], lead / 30)), -1)
    parents = _oracle_mass(model.parent(context), 2)
    expected = torch.zeros_like(x)
    for g, bank in enumerate(model.bank):
        children = _oracle_mass(model.local[g](context), 2)
        for j, expert in enumerate(bank):
            mass = parents[..., g] * children[..., j]
            expected = expected + mass[..., None] * expert(x, lead)
    torch.testing.assert_close(actual, expected)
    model.chunk = 100
    all_at_once, full_aux = model(x, geo, lead)
    torch.testing.assert_close(actual, all_at_once)
    torch.testing.assert_close(aux, full_aux)


def test_single_route_has_task_and_balancing_gradients_and_skips_unused_leaves():
    model = HierarchicalMoE(4, 8, 2, 3, 1, 1, 5)
    x = torch.randn(1, 2, 4, 4)
    geo = torch.ones(2, 4, 12) / 12
    with torch.no_grad():
        for gate in (model.parent, *model.local):
            gate.weight.zero_()
            gate.bias.zero_()
            gate.bias[0] = 1.
    visited = []
    for g, bank in enumerate(model.bank):
        for j, expert in enumerate(bank):
            expert.register_forward_pre_hook(
                lambda _, args, g=g, j=j: visited.append((g, j, len(args[0])))
            )
    y, loss = model(x, geo, 30)
    assert visited == [(0, 0, 5), (0, 0, 3)]
    torch.testing.assert_close(y, model.bank[0][0](x, 30))
    assert loss.item() == pytest.approx(3.)
    gates = (model.parent.bias, model.local[0].bias)
    for obj in (y.square().mean(), loss):
        gradients = torch.autograd.grad(obj, gates, retain_graph=True)
        assert all(g.isfinite().all() and g.abs().sum() > 0 for g in gradients)


def test_factory_layers_receive_the_requested_step_on_both_projections():
    calls = []

    class Timed(nn.Linear):
        def forward(self, x, lead):
            calls.append((self.in_features, self.out_features, lead))
            return super().forward(x)

    model = HierarchicalMoE(4, 7, 2, 2, 1, 1, 4, linear_factory=Timed)
    model(torch.ones(1, 1, 1, 4), torch.ones(1, 1, 12) / 12, 14)
    assert calls == [(4, 7, 14), (7, 4, 14)]


def test_invalid_routes_and_lead():
    with pytest.raises(ValueError):
        HierarchicalMoE(4, 8, 2, 2, 3, 1, 4)
    with pytest.raises(ValueError):
        HierarchicalMoE(4, 8, 2, 2, 1, 3, 4)
    model = HierarchicalMoE(4, 8, 2, 2, 1, 1, 4)
    with pytest.raises(ValueError):
        model(torch.ones(1, 1, 1, 4), torch.ones(1, 1, 12) / 12, 0)


def test_seasonal_gates_give_each_region_and_hemisphere_its_own_cycle():
    plain = HierarchicalMoE(5, 8, 3, 4, 1, 1, 7).double()
    model = HierarchicalMoE(5, 8, 3, 4, 1, 1, 7, seasonal=True).double()
    assert model.parent_season.shape == (3, 50) and model.local_season.shape == (3, 4, 50)
    model.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randn(2, 4, 3, 5, dtype=torch.double)
    geo = torch.zeros(4, 3, 12, dtype=torch.double)
    geo[:2, :, 7] = 1.   # one ocean in the south
    geo[2:, :, 0] = 1.   # one continent in the north
    tilt = torch.tensor([-.9, -.3, .3, .9], dtype=torch.double)[:, None].expand(4, 3)
    winter = torch.tensor([[0., 1., 0., 1.]], dtype=torch.double).expand(2, 4)
    summer = torch.tensor([[0., -1., 0., 1.]], dtype=torch.double).expand(2, 4)
    expected, _ = plain(x, geo, 3)
    torch.testing.assert_close(model(x, geo, 3, winter, tilt)[0], expected)

    def parents(season):
        seen = []
        hook = model.bank[0][0].register_forward_hook(lambda *_: None)
        hook.remove()
        logits = []
        original = model._block

        def spy(block, local, lead, cycle):
            inputs = torch.cat((block, local, block.new_full((len(block), 1), lead / 30)), 1)
            logits.append(model.parent(inputs) + cycle @ model.parent_season.T)
            return original(block, local, lead, cycle)
        model._block = spy
        model(x, geo, 3, season, tilt)
        del model._block
        return torch.cat(logits).reshape(2, 4, 3, 3)

    with torch.no_grad():
        # Region 7 prefers group 2 when cos(annual phase) is positive: feature 7*4+1.
        model.parent_season[2, 7 * 4 + 1] = 50.
    shift = parents(winter) - parents(summer)
    torch.testing.assert_close(shift[:, :2, :, 2], torch.full((2, 2, 3), 100., dtype=torch.double))
    assert not shift[:, 2:].any() and not shift[..., :2].any()
    assert (model(x, geo, 3, winter, tilt)[0] - expected)[:, :2].abs().max() > 0
    torch.testing.assert_close(model(x, geo, 3, winter, tilt)[0][:, 2:], expected[:, 2:])
    with torch.no_grad():
        model.parent_season.zero_()
        # The annual cycle times sin(latitude) separates the hemispheres inside one region.
        model.parent_season[1, 49] = 10.
    lean = parents(winter)[..., 1] - parents(summer)[..., 1]
    torch.testing.assert_close(lean, (20 * tilt).expand(2, 4, 3))
    # Two samples of one batch may be in different seasons.
    mixed = torch.cat((winter[:1], summer[:1]))
    both = model(x, geo, 3, mixed, tilt)[0]
    torch.testing.assert_close(both[0], model(x[:1], geo, 3, winter[:1], tilt)[0][0])
    torch.testing.assert_close(both[1], model(x[1:], geo, 3, summer[:1], tilt)[0][0])
    for season, lean in ((None, tilt), (winter, None), (winter[:1], tilt), (winter, tilt[:2])):
        with pytest.raises(ValueError, match="seasonal"):
            model(x, geo, 3, season, lean)
