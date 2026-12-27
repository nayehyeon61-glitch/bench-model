"""Checks of analysis scripts that hold logic of their own."""
import importlib.util
from pathlib import Path

import torch

from aerofno.v3.scores import crps, verify


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_block_moments_match_the_scorecard_on_cells_and_tell_shared_from_independent_spread():
    moments = load('spread_by_scale').moments
    torch.manual_seed(4)
    area = torch.tensor([1., 2., 2., 1.], dtype=torch.float64).view(1, 1, 4, 1).expand(1, 1, 4, 8)
    area = area / area.sum()
    x, truth = torch.randn(6, 3, 4, 8, dtype=torch.float64), torch.randn(3, 4, 8, dtype=torch.float64)
    scored = verify(x, truth, area)
    error, spread, score = moments(x, truth, area, 1)
    torch.testing.assert_close(error, scored['mse'])
    torch.testing.assert_close(spread, scored['var'])
    torch.testing.assert_close(score, scored['fair'])
    # Block 0 is the global mean.
    error, spread, score = moments(x, truth, area, 0)
    mean, target = (x * area).sum((-2, -1)), (truth * area[0]).sum((-2, -1))
    torch.testing.assert_close(error, (mean.mean(0) - target).square())
    torch.testing.assert_close(spread, mean.var(0))
    torch.testing.assert_close(score, crps(mean, target, 1.))
    # Members that differ by one offset everywhere keep their spread at every scale.
    offset = torch.randn(6, 3, 1, 1, dtype=torch.float64)
    for block in (1, 2, 4, 0):
        torch.testing.assert_close(moments(offset.expand(6, 3, 4, 8), truth, area, block)[1], offset[:, :, 0, 0].var(0))
    # Independent cells average out, so their spread shrinks as the blocks grow.
    cells = moments(x, truth, area, 1)[1]
    assert (moments(x, truth, area, 2)[1] < .5 * cells).all() and (moments(x, truth, area, 0)[1] < .2 * cells).all()
