"""Feed-forward layers of the stages: sparse regional experts, or one wide layer with regional modulation."""
import torch
from torch import nn
from torch.nn import functional as F


class _Expert(nn.Module):
    def __init__(self, width, hidden, linear_factory):
        super().__init__()
        self.timed = linear_factory is not None
        make = linear_factory if self.timed else nn.Linear
        self.up = make(width, hidden)
        self.down = make(hidden, width)

    def forward(self, x, lead):
        if self.timed:
            return self.down(F.silu(self.up(x, lead)), lead)
        return self.down(F.silu(self.up(x)))


def _dispatch(logits, k):
    """Bucket selected (row, weight) pairs and estimate actual load gradients."""
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    values, ids = logits.topk(k, dim=-1)
    probabilities = logits.softmax(-1)
    if k == 1:
        # Keep unit mass in the forward pass. A one-entry softmax alone
        # would give the router no task gradient.
        p = probabilities.gather(1, ids)
        weights = 1 + (p - p.detach())
    else:
        weights = values.softmax(-1)
    ids = ids.flatten()
    sizes = ids.bincount(minlength=logits.shape[-1])
    soft = probabilities.sum(0)
    # Forward counts per token, straight-through derivative of soft traffic.
    traffic = sizes.to(soft) / k + (soft - soft.detach())
    order = ids.argsort(stable=True)
    splits = sizes.tolist()
    rows = (order // k).split(splits)
    mass = weights.flatten().index_select(0, order).split(splits)
    return zip(rows, mass), traffic


def _balance(traffic):
    """Traffic-weighted CV² within each sibling set, ignoring unused parents."""
    total = traffic.detach().sum(-1, keepdim=True)
    n = traffic.shape[-1]
    error = (traffic - total / n).square().sum(-1, keepdim=True)
    return (n * error / total.clamp_min(1)).sum() / total.sum().clamp_min(1)


class HierarchicalMoE(nn.Module):
    """Weather-, geography-, season- and lead-dependent routing with no capacity limit.

    Each token reaches top_groups parents and top_experts leaves *per parent*.
    Both gates see 7 continental and 5 ocean fractions plus lead / 30. Parents
    learn how to group the regions and weather states. A linear_factory
    may supply temporal LoRA layers with a forward(x, lead) interface.

    With seasonal=True both gates also get one annual and one semiannual cycle
    per region (regional fractions times the four calendar harmonics) and the
    annual cycle times sin(latitude), which has opposite signs in the two
    hemispheres. An expert can then serve, say, the winter storm track of one
    ocean. These weights start at zero, so the routing starts as without them.
    """

    SEASONAL = 12 * 4 + 2

    def __init__(self, width, hidden, groups, experts, top_groups, top_experts,
                 chunk, linear_factory=None, seasonal=False):
        super().__init__()
        sizes = (width, hidden, groups, experts, top_groups, top_experts, chunk)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("MoE dimensions and chunk size must be positive integers")
        if top_groups > groups or top_experts > experts:
            raise ValueError("Requested more routes than available branches")
        self.width, self.chunk = width, chunk
        self.top_groups, self.top_experts = top_groups, top_experts
        self.parent = nn.Linear(width + 13, groups)
        self.local = nn.ModuleList(nn.Linear(width + 13, experts) for _ in range(groups))
        self.seasonal = bool(seasonal)
        if self.seasonal:
            self.parent_season = nn.Parameter(torch.zeros(groups, self.SEASONAL))
            self.local_season = nn.Parameter(torch.zeros(groups, experts, self.SEASONAL))
        self.bank = nn.ModuleList(
            nn.ModuleList(_Expert(width, hidden, linear_factory) for _ in range(experts))
            for _ in range(groups)
        )

    def _block(self, x, geo, lead, cycle=None):
        time = x.new_full((len(x), 1), lead / 30)
        inputs = torch.cat((x, geo.to(x), time), dim=1)
        top = self.parent(inputs)
        if cycle is not None:
            top = top + cycle @ self.parent_season.T
        parents, coarse = _dispatch(top, self.top_groups)
        fine = []
        out = torch.zeros_like(x)
        for g, (rows, group_mass) in enumerate(parents):
            if not rows.numel():
                fine.append(coarse.new_zeros(len(self.bank[g])))
                continue
            logits = self.local[g](inputs.index_select(0, rows))
            if cycle is not None:
                logits = logits + cycle.index_select(0, rows) @ self.local_season[g].T
            children, load = _dispatch(logits, self.top_experts)
            fine.append(load)
            for e, (local_rows, expert_mass) in enumerate(children):
                if not local_rows.numel():
                    continue
                tokens = rows.index_select(0, local_rows)
                weight = group_mass.index_select(0, local_rows) * expert_mass
                y = self.bank[g][e](x.index_select(0, tokens), lead)
                out.index_add_(0, tokens, (y * weight[:, None]).to(x.dtype))
        return out, coarse, torch.stack(fine)

    def forward(self, x, regions, lead, season=None, tilt=None):
        """Return a [B,H,W,D] residual and a scalar routing loss.

        regions has shape [H,W,12]. Lead is the forecast step in 12 h units.
        A seasonal router also needs season [B,4], the sine and cosine of the
        annual and the semiannual phase, and tilt [H,W], the sine of latitude.
        """
        if x.ndim != 4 or x.shape[-1] != self.width or not x.numel():
            raise ValueError("Expected a nonempty [B,H,W,width] latent field")
        if regions.shape != (*x.shape[1:3], 12) or regions.device != x.device:
            raise ValueError("Expected matching [H,W,12] regional fractions")
        if type(lead) is not int or not 1 <= lead <= 30:
            raise ValueError("Expected a forecast step from 1 to 30")
        if self.seasonal and (season is None or tilt is None or season.shape != (len(x), 4)
                              or tilt.shape != x.shape[1:3]):
            raise ValueError("A seasonal router needs season [B,4] and tilt [H,W]")
        flat = x.reshape(-1, self.width)
        geo = regions.reshape(-1, 12)
        outputs = []
        parent_total = child_total = 0
        for start in range(0, len(flat), self.chunk):
            block = flat[start:start+self.chunk]
            tokens = torch.arange(start, start+len(block), device=x.device)
            sites = tokens % len(geo)
            local = geo.index_select(0, sites)
            cycle = None
            if self.seasonal:
                phase = season.index_select(0, tokens // len(geo)).to(block)
                lean = tilt.reshape(-1).index_select(0, sites).to(block)
                cycle = torch.cat(((local.to(block)[:, :, None] * phase[:, None, :]).flatten(1),
                                   lean[:, None] * phase[:, :2]), 1)
            y, parent, child = self._block(block, local, lead, cycle)
            outputs.append(y)
            parent_total = parent_total + parent
            child_total = child_total + child
        # Aggregate before penalizing. Chunk boundaries must not impose a
        # separate load target on each geographical strip.
        aux = _balance(parent_total[None]) + _balance(child_total)
        return torch.cat(outputs).reshape_as(x), aux


class WideLayer(nn.Module):
    """One feed-forward layer that every token uses in full.

    With `signals` above zero every hidden unit has receptors for the signals
    of the Generator. They make it louder or silent, between twice and none of
    its activation. They start at zero, which changes nothing.
    """

    def __init__(self, width, hidden, linear_factory, signals=0):
        super().__init__()
        self.up = linear_factory(width, hidden)
        self.down = linear_factory(hidden, width)
        self.receptors = None
        if signals:
            self.receptors = nn.Linear(signals, hidden, bias=False)
            nn.init.zeros_(self.receptors.weight)

    def forward(self, x, lead, signals=None, drop=0.):
        """drop is the dropout rate of the hidden units."""
        active = F.silu(self.up(x, lead))
        if signals is not None:
            active = active * (1 + self.receptors(signals).tanh())
        if drop:
            active = F.dropout(active, drop)
        return self.down(active, lead)


class Generator(nn.Module):
    """A small network that makes a network of its own for every cell of the globe.

    It reads the latent field before stage A, which holds the weather, the
    place, the season and the noise of the member, and sends a few signals to
    the wide layers of all four stages. Their hidden units answer by their
    receptors. So what one cell of the globe passes through is
    down * diag(1 + tanh(R s)) * silu(up x), a network that the signals s
    choose there and then. This is a hypernetwork (Ha, Dai and Le, 2016) with
    a code per hidden unit. With units that divide (aerofno.v3.growth) it is
    also the gate of a mixture of experts that grows (Waterhouse and Robinson,
    1995): two daughters with opposite receptors share the globe between them.

    With `signs` it also reads that many signs of the processes that make
    turbulence (aerofno.v3.turbulence). Their weights start at zero.

    With `grain` it reads that many random values, which every member of an
    ensemble draws for every cell (aerofno.v3.noise.Stream). Then the members
    are different networks cell by cell, and what they forecast differs at
    the scale of the grid, where the smooth noise fields have no power. Every
    grain speaks once for itself and once with each sign, so the signs decide
    how loud chance is at a place. These weights start at zero as well.

    With `fine` it reads that many numbers of the fine part inside the cell,
    beyond what the cell means let expect: what an analysis on finer cells
    holds at the issue time, and afterwards what the flow drew for this
    member (aerofno.v3.flow). So the network of a cell is made for the fine
    part from which the dynamical core of the member started there. These
    weights start at zero too.
    """

    def __init__(self, width, signals, linear_factory, signs=0, grain=0, fine=0):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.hear = linear_factory(width, 2 * signals)
        self.tell = linear_factory(2 * signals, signals)
        # Signals of one size, like the normalized inputs of the units.
        self.even = nn.LayerNorm(signals, elementwise_affine=False)
        self.sense = None
        if signs:
            self.sense = nn.Linear(signs, 2 * signals, bias=False)
            nn.init.zeros_(self.sense.weight)
        self.chance = None
        if grain:
            self.chance = nn.Linear(grain * (1 + signs), 2 * signals, bias=False)
            nn.init.zeros_(self.chance.weight)
        self.inside = None
        if fine:
            self.inside = nn.Linear(fine, 2 * signals, bias=False)
            nn.init.zeros_(self.inside.weight)

    def forward(self, h, lead, signs=None, grain=None, fine=None):
        """h [B,H,W,D], signs [B,H,W,S], grain [B,H,W,G] and fine [B,H,W,N] give the signals [B,H,W,K].

        Without grain the member has no chance of its own, and without fine
        nothing is known of the inside of its cells beyond the estimate.
        """
        heard = self.hear(self.norm(h), lead)
        if signs is not None:
            heard = heard + self.sense(signs)
        if fine is not None:
            heard = heard + self.inside(fine)
        if grain is not None:
            if signs is not None:
                grain = torch.cat((grain, (grain[..., None] * signs[..., None, :]).flatten(-2)), -1)
            heard = heard + self.chance(grain)
        return self.even(self.tell(F.silu(heard), lead))


class Rest(nn.Module):
    """A small network for what the copies of the trunk leave unexplained.

    Members that are copies of one network with weights transformed by chance
    (Generator with `grain`) differ only as far as the trunk turns chance into
    weather. The spread that the truth has beyond that is left to this
    network, which works in another way: it expands what is known of the cell
    into features, the latent field and the signs of turbulence with their
    sizes, and the features decide how much of every grain of chance each
    variable gets, added to the forecast directly. Its last layer starts at
    zero.
    """

    def __init__(self, width, channels, grain, signs, features):
        super().__init__()
        self.grain = grain
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width + 2 * signs, features)
        self.amount = nn.Linear(features, grain * channels)
        nn.init.zeros_(self.amount.weight)
        nn.init.zeros_(self.amount.bias)

    def forward(self, h, grain, signs=None):
        """h [B,H,W,D], grain [B,H,W,G] and signs [B,H,W,S] give [B,C,H,W] in units of the prior spread."""
        seen = self.norm(h)
        if signs is not None:
            seen = torch.cat((seen, signs, signs.abs()), -1)
        amount = self.amount(F.silu(self.expand(seen))).unflatten(-1, (self.grain, -1))
        return torch.einsum("bhwg,bhwgc->bchw", grain, amount)


class Addition(nn.Module):
    """One more term of the forecast, for what the terms before it leave unexplained.

    It reads what is known of a cell as one vector: the latent field that the
    trunk hands to its readout, what entered the trunk, and the signs of
    turbulence with their sizes if the network computes them. `units` hidden
    units expand that vector into features, and a linear layer adds them to
    every variable. The weights are generated from outside, by a search that
    is rewarded for the error they explain on days that trained nothing
    (aerofno.v3.meta). The output layer starts at zero.
    """

    def __init__(self, inputs, channels, units):
        super().__init__()
        self.expand = nn.Linear(inputs, units)
        self.amount = nn.Linear(units, channels)
        nn.init.zeros_(self.amount.weight)
        nn.init.zeros_(self.amount.bias)

    def forward(self, seen):
        """seen [B,H,W,F] gives [B,C,H,W] in units of the prior spread."""
        return self.amount(F.silu(self.expand(seen))).permute(0, 3, 1, 2)


class Modulation(nn.Module):
    """Scale and shift of a normalized latent field by region, season and noise.

    It gives a dense layer what routing gives sparse experts: a shift moves
    hidden units past their threshold, so different units serve different
    regions and seasons, but no token has to be gathered and scattered. Every
    region has a constant, an annual and a semiannual part, and the annual
    part times sin(latitude) separates the hemispheres. This is the feature-wise
    modulation of Perez et al. (2018) in the place of the affine map of a layer
    normalization. The noise fields enter the same way in every stage, as in
    FGN (Alet et al., 2025). All of it starts at zero.
    """

    def __init__(self, width, noises, seasonal, linear_factory):
        super().__init__()
        self.phases = 5 if seasonal else 1
        # Regions times phases, and the two annual phases times sin(latitude).
        self.weight = nn.Parameter(torch.zeros(12 * self.phases + 2 * (self.phases > 1), 2 * width))
        self.noise = linear_factory(noises, 2 * width)
        nn.init.zeros_(self.noise.weight)
        self.place = None

    def locate(self, cells, rank):
        """Add a learned scale and shift for every single cell, of the given rank."""
        self.place = nn.Parameter(torch.randn(cells, rank))
        self.place_weight = nn.Parameter(torch.zeros(rank, self.weight.shape[1]))

    def forward(self, x, regions, lead, season, tilt, noise):
        """x and the result are [B,H,W,D], regions [H,W,12], season [B,4], tilt [H,W], noise [B,H,W,K]."""
        b, h, w, d = x.shape
        n = 12 * self.phases
        table = self.weight[:n].view(12, self.phases, 2 * d)
        # One product: how much every cell has of each source, times the effect of that source.
        with torch.autocast(x.device.type, enabled=False):
            share = [regions.flatten(0, 1).expand(b, -1, -1)]
            if season is None:
                effect = [table[:, 0].expand(b, -1, -1)]
            else:
                phase = torch.cat((season.new_ones(b, 1), season), 1)
                share.append(tilt.reshape(1, -1, 1).expand(b, -1, -1))
                effect = [torch.einsum("bk,rkd->brd", phase, table), (season[:, :2] @ self.weight[n:])[:, None]]
            if self.place is not None:
                share.append(self.place.expand(b, -1, -1))
                effect.append(self.place_weight.expand(b, -1, -1))
            both = (torch.cat(share, -1) @ torch.cat(effect, 1)).view(b, h, w, 2 * d)
        if noise is not None:
            both = both + self.noise(noise, lead)
        scale, shift = both.chunk(2, -1)
        return torch.addcmul(x + shift, x, scale)
