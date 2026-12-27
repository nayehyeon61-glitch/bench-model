"""Supervised pressure-coordinate constraints for the QuarterFNO 83-field state."""
import torch
from torch import nn


class Physics(nn.Module):
    """Physical consistency of 12-hour changes on an open pressure column.

    Inputs are physical [B,83,H,W] fields in Atlas order. Areas [1,1,H,W]
    sum to one over the globe. Output losses are dimensionless batch means.

    * mass is a global mean sea-level-pressure tendency proxy, scaled by
      100 Pa. The 83-field state has no prognostic surface pressure, so it
      cannot provide a dry-air mass budget.
    * water compares column vapour change plus trailing precipitation
      (10 kg/m² scale), energy compares the change in integrated moist
      static plus horizontal kinetic energy (10 MJ/m² scale).
    * hydrostatic compares layer geopotential thickness against the virtual
      temperature hypsometric estimate, correcting for the target's own
      pressure-grid quadrature residual (100 m²/s² scale).

    Changes are matched to analyses rather than forced to zero. Radiation,
    evaporation and lateral fluxes are absent. Both changes start at the
    same previous state, so that term cancels in the profile differences.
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

    def forward(self, previous, prediction, target, area, surface_pressure=None):
        if (prediction.ndim != 4 or prediction.size(1) != 83
                or previous.shape != prediction.shape or target.shape != prediction.shape):
            raise ValueError("All states must have the same [B,83,H,W] shape")
        b, _, h, w = prediction.shape
        if area.shape != (1, 1, h, w):
            raise ValueError("Expected normalized global cell areas [1,1,H,W]")
        if not all(x.is_floating_point() and x.device == prediction.device
                   for x in (prediction, previous, target, area)):
            raise ValueError("Expected floating point states and areas on the same device")

        # Keep pressure and the column sums out of half precision.
        dtype = torch.float64 if prediction.dtype == torch.float64 else torch.float32
        p = self.levels_hpa.to(device=prediction.device, dtype=dtype) * 100
        area = area.detach().to(dtype)
        target = target.detach()
        lower, upper = p[:, 1:], p[:, :-1]
        layer = (lower - upper) / 9.80665  # kg/m²
        if surface_pressure is not None:
            if surface_pressure.shape != (b, 1, h, w):
                raise ValueError("Expected surface_pressure [B,1,H,W] in Pa")
            ps = surface_pressure.detach().to(device=p.device, dtype=dtype)
            if not torch.isfinite(ps).all() or (ps <= 1100).any():
                raise ValueError("Surface pressure must be finite and supplied in Pa")
            layer = layer * (lower <= ps)

        def adjacent(x):
            return 0.5 * (x[:, :-1] + x[:, 1:])

        def integral(x):
            return (adjacent(x) * layer).sum(dim=1, keepdim=True)

        def weighted_mse(error, weight):
            denominator = weight.sum((1, 2, 3)).clamp_min(1e-12)
            return ((weight * error.square()).sum((1, 2, 3)) / denominator).mean()

        # Form a separate spatial integral per sample before squaring.
        p0 = previous[:, 1:2].detach().to(dtype)
        forecast_dp = prediction[:, 1:2].to(dtype) - p0
        observed_dp = target[:, 1:2].to(dtype) - p0
        mass = (((forecast_dp - observed_dp) * area).sum((1, 2, 3)) / 100).square().mean()

        def difference(start):
            block = slice(start, start + 13)
            return prediction[:, block].to(dtype) - target[:, block].to(dtype)

        dt, dq, dz = difference(5), difference(18), difference(57)
        rain = prediction[:, 4:5].to(dtype) - target[:, 4:5].to(dtype)
        columns = area * (layer.sum(1, keepdim=True) > 0)
        water = weighted_mse((integral(dq) + 1000 * rain) / 10, columns)

        de = 1004.0 * dt + 2.5e6 * dq + dz
        for start in (31, 44):
            block = slice(start, start + 13)
            wind = prediction[:, block].to(dtype)
            truth = target[:, block].to(dtype)
            de = de + 0.5 * (wind - truth) * (wind + truth)
        energy = weighted_mse(integral(de) / 1e7, columns)

        # Tv = T (1 + 0.608 q), q in kg/kg. Atlas z is geopotential, not height.
        dtv = dt * (1 + 0.608 * target[:, 18:31].to(dtype))
        dtv = dtv + 0.608 * prediction[:, 5:18].to(dtype) * dq
        thickness = dz[:, :-1] - dz[:, 1:]
        residual = thickness - 287.05 * adjacent(dtv) * torch.log(lower / upper)
        hydrostatic = weighted_mse(residual / 100, area * layer)
        return dict(mass=mass, water=water, energy=energy, hydrostatic=hydrostatic)
