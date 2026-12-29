"""Pressure-column diagnostics of the QuarterFNO 83-field state, scored as an ensemble."""
import torch
from torch import nn

from .scores import crps


class Physics(nn.Module):
    """Proper scores of four derived quantities on an open pressure column.

    Members are physical [B,M,83,H,W] fields in Atlas order and the target is
    [B,83,H,W]. Areas [1,1,H,W] sum to one over the globe. Each output is the
    ensemble CRPS of a dimensionless diagnostic, averaged over the batch.
    With one member it is the absolute error of that diagnostic.

    * mass is the global mean sea-level pressure, scaled by 100 Pa. The
      83-field state has no prognostic surface pressure, so this is a proxy
      and not a dry-air mass budget.
    * water is column vapour plus trailing precipitation (10 kg/m² scale).
      energy is the column integral of moist static plus horizontal kinetic
      energy (10 MJ/m² scale).
    * hydrostatic is the residual between layer geopotential thickness and the
      virtual temperature hypsometric estimate (100 m²/s² scale).

    A squared penalty on these quantities would reward members for collapsing
    onto their mean. The CRPS keeps the constraint without that bias: it is
    smallest when the diagnostics of the members are distributed like those
    of the analysis. Radiation, evaporation and lateral fluxes are absent, so
    the diagnostics are matched to the analysis rather than forced to balance.
    Optional valid-time surface_pressure [B,1,H,W] in Pa is a label-only
    layer mask. Use complete layers above ground when supplied. Otherwise
    integrate the given levels, which may include extrapolated data over
    terrain. Never substitute sea-level pressure for surface pressure.
    """

    def __init__(self, levels):
        super().__init__()
        p = torch.as_tensor(levels, dtype=torch.float64).detach()
        if (p.shape != (13,) or not torch.isfinite(p).all()
                or p[0] <= 0 or p[-1] > 1100 or not (p.diff() > 0).all()):
            raise ValueError("Expected 13 strictly increasing positive pressure levels in hPa")
        self.register_buffer("levels_hpa", p.view(1, 13, 1, 1), persistent=False)

    def diagnose(self, state, layer, area):
        """Return mass [N], water and energy [N,1,H,W] and hydrostatic [N,12,H,W]."""
        lower, upper = self.levels_hpa[:, 1:].to(state) * 100, self.levels_hpa[:, :-1].to(state) * 100

        def adjacent(x):
            return 0.5 * (x[:, :-1] + x[:, 1:])

        def integral(x):
            return (adjacent(x) * layer).sum(dim=1, keepdim=True)

        t, q, u, v, z = (state[:, start:start + 13] for start in (5, 18, 31, 44, 57))
        mass = (state[:, 1:2] * area).sum((1, 2, 3)) / 100
        water = (integral(q) + 1000 * state[:, 4:5]) / 10
        energy = integral(1004.0 * t + 2.5e6 * q + z + 0.5 * (u.square() + v.square())) / 1e7
        # Tv = T (1 + 0.608 q), q in kg/kg. Atlas z is geopotential, not height.
        virtual = t * (1 + 0.608 * q)
        thickness = z[:, :-1] - z[:, 1:]
        hydrostatic = (thickness - 287.05 * adjacent(virtual) * torch.log(lower / upper)) / 100
        return dict(mass=mass, water=water, energy=energy, hydrostatic=hydrostatic)

    def forward(self, prediction, target, area, surface_pressure=None, fair=1.):
        if (prediction.ndim != 5 or prediction.size(2) != 83
                or target.shape != (prediction.size(0), *prediction.shape[2:])):
            raise ValueError("Expected members [B,M,83,H,W] and a target [B,83,H,W]")
        b, m, _, h, w = prediction.shape
        if area.shape != (1, 1, h, w):
            raise ValueError("Expected normalized global cell areas [1,1,H,W]")
        if not all(x.is_floating_point() and x.device == prediction.device
                   for x in (prediction, target, area)):
            raise ValueError("Expected floating point states and areas on the same device")

        # Keep pressure and the column sums out of half precision.
        dtype = torch.float64 if prediction.dtype == torch.float64 else torch.float32
        p = self.levels_hpa.to(device=prediction.device, dtype=dtype) * 100
        area = area.detach().to(dtype)
        target = target.detach().to(dtype)
        prediction = prediction.to(dtype)
        lower, upper = p[:, 1:], p[:, :-1]
        layer = ((lower - upper) / 9.80665).expand(b, -1, h, w)  # kg/m²
        if surface_pressure is not None:
            if surface_pressure.shape != (b, 1, h, w):
                raise ValueError("Expected surface_pressure [B,1,H,W] in Pa")
            ps = surface_pressure.detach().to(device=p.device, dtype=dtype)
            if not torch.isfinite(ps).all() or (ps <= 1100).any():
                raise ValueError("Surface pressure must be finite and supplied in Pa")
            layer = layer * (lower <= ps)

        truth = self.diagnose(target, layer, area)
        members = self.diagnose(prediction.flatten(0, 1), layer.repeat_interleave(m, 0), area)
        columns = area * (layer.sum(1, keepdim=True) > 0)
        weights = dict(mass=None, water=columns, energy=columns, hydrostatic=area * layer)
        fair = fair if m > 1 else 0.
        out = {}
        for name, weight in weights.items():
            # crps expects the member axis first.
            score = crps(members[name].unflatten(0, (b, m)).transpose(0, 1), truth[name], fair)
            if weight is None:
                out[name] = score.mean()
                continue
            denominator = weight.sum((1, 2, 3)).clamp_min(1e-12)
            out[name] = ((weight * score).sum((1, 2, 3)) / denominator).mean()
        return out
