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
