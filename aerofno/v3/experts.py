"""Two-level sparse dispatch for a field of grid-cell tokens."""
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
    """Weather-, geography- and lead-dependent routing with no capacity limit.

    Each token reaches top_groups parents and top_experts leaves *per parent*.
    Both gates see 7 continental and 5 ocean fractions plus lead / 30. Parents
    learn how to group the regions and weather states. A linear_factory
    may supply temporal LoRA layers with a forward(x, lead) interface.
    """

    def __init__(self, width, hidden, groups, experts, top_groups, top_experts,
                 chunk, linear_factory=None):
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
        self.bank = nn.ModuleList(
            nn.ModuleList(_Expert(width, hidden, linear_factory) for _ in range(experts))
            for _ in range(groups)
        )

    def _block(self, x, geo, lead):
        time = x.new_full((len(x), 1), lead / 30)
        inputs = torch.cat((x, geo.to(x), time), dim=1)
        parents, coarse = _dispatch(self.parent(inputs), self.top_groups)
        fine = []
        out = torch.zeros_like(x)
        for g, (rows, group_mass) in enumerate(parents):
            if not rows.numel():
                fine.append(coarse.new_zeros(len(self.bank[g])))
                continue
            logits = self.local[g](inputs.index_select(0, rows))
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

    def forward(self, x, regions, lead):
        """Return a [B,H,W,D] residual and a scalar routing loss.

        regions has shape [H,W,12]. Lead is the forecast step in 12 h units.
        """
        if x.ndim != 4 or x.shape[-1] != self.width or not x.numel():
            raise ValueError("Expected a nonempty [B,H,W,width] latent field")
        if regions.shape != (*x.shape[1:3], 12) or regions.device != x.device:
            raise ValueError("Expected matching [H,W,12] regional fractions")
        if type(lead) is not int or not 1 <= lead <= 30:
            raise ValueError("Expected a forecast step from 1 to 30")
        flat = x.reshape(-1, self.width)
        geo = regions.reshape(-1, 12)
        outputs = []
        parent_total = child_total = 0
        for start in range(0, len(flat), self.chunk):
            block = flat[start:start+self.chunk]
            sites = torch.arange(start, start+len(block), device=x.device) % len(geo)
            y, parent, child = self._block(block, geo.index_select(0, sites), lead)
            outputs.append(y)
            parent_total = parent_total + parent
            child_total = child_total + child
        # Aggregate before penalizing. Chunk boundaries must not impose a
        # separate load target on each geographical strip.
        aux = _balance(parent_total[None]) + _balance(child_total)
        return torch.cat(outputs).reshape_as(x), aux
