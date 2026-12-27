"""Attention that ties every cell to its surroundings and to the whole globe."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EARTH = 6.371  # radius in 1000 km
NEAREST, FARTHEST = 1., 20.  # initial reach of the first and the last head in 1000 km


def blocks(lat, lon, area, rows=8):
    """Area weights [blocks, H*W] of about `rows` by `2 * rows` blocks, and distances [H*W, blocks] in 1000 km."""
    h, w = len(lat), len(lon)
    rows = min(rows, h)
    row = np.arange(h) * rows // h
    column = np.arange(w) * min(2 * rows, w) // w
    member = (row[:, None] * (column[-1] + 1) + column).ravel()
    weight = np.zeros((member.max() + 1, h * w))
    weight[member, np.arange(h * w)] = np.asarray(area, dtype=np.float64).ravel()
    weight /= weight.sum(1, keepdims=True)
    phi, lam = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    point = np.stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)), -1).reshape(-1, 3)
    centre = weight @ point
    centre /= np.linalg.norm(centre, axis=1, keepdims=True)
    distance = EARTH * np.arccos((point @ centre.T).clip(-1, 1))
    return torch.from_numpy(weight).float(), torch.from_numpy(distance).float()


class Links(nn.Module):
    """Every cell attends to the means of all blocks of the globe.

    Each head favours blocks within its own learned reach, by the penalty
    distance / reach on its logits. The reaches start between 1000 km, the
    surroundings of a cell, and 20000 km, which is the whole globe. Every
    block has a learned key, so a cell can also ask for one place, as a
    teleconnection does. The output starts at zero.
    """

    def __init__(self, width, heads, count):
        super().__init__()
        if type(heads) is not int or heads < 1 or width % heads:
            raise ValueError("links must be zero or a number of heads that divides the latent width")
        self.heads = heads
        self.place = nn.Parameter(torch.randn(count, width) * .05)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.out.weight)
        self.reach = nn.Parameter(torch.linspace(np.log(NEAREST), np.log(FARTHEST), heads))

    def forward(self, x, pool, distance):
        """x and the result are [B,H,W,D], pool [N,H*W], distance [H*W,N]."""
        b, h, w, d = x.shape
        cells = x.flatten(1, 2)
        tokens = pool @ cells + self.place

        def split(v):
            return v.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        q, k, v = split(self.query(cells)), split(self.key(tokens)), split(self.value(tokens))
        penalty = -distance / self.reach.exp()[:, None, None]
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=penalty.to(q.dtype)[None])
        return self.out(mixed.transpose(1, 2).flatten(2)).view(b, h, w, d)
