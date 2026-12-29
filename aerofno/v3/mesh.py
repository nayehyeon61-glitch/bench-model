"""Self-attention between tiles of cells over the whole globe, for fine grids.

The convolutions of the trunk reach a fixed number of cells. On the 5.6 degree
grid the four stages together see as far as weather travels in 12 hours, on
the 1.5 degree grid only a quarter of that. So every stage can be given a
transformer on tiles of `cells` by `cells` cells, 6 by 6 degrees at 1.5
degrees, where every tile attends to every other one. Networks for this grid
that compare with GenCast do the same at their coarsest level (U-Cast,
arXiv 2604.09041; Sonny-ENS, arXiv 2611.01614).
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .links import EARTH, FARTHEST, NEAREST
from .local import geocyclic


def settings(arch):
    """The settings of the attention between tiles, or None for an architecture without it."""
    mesh = arch['mesh']
    if not mesh:
        return None
    if set(mesh) != {'cells', 'channels', 'heads', 'blocks'} or any(type(v) is not int or v < 1 for v in mesh.values()):
        raise ValueError('mesh must be empty, or have positive integers for cells, channels, heads and blocks')
    if mesh['channels'] * mesh['cells'] ** 2 % mesh['heads']:
        raise ValueError('mesh: heads must divide channels * cells^2, the width of a tile')
    return mesh


class Tiles:
    """Cuts [B,H,W,C] into tiles and puts them together again.

    A grid with poles has an odd number of rows. The missing rows continue
    over the poles on the opposite meridian.
    """

    def __init__(self, height, width, cells, poles):
        if width % cells:
            raise ValueError('The tiles of the mesh must divide the number of longitudes')
        self.cells, self.poles = cells, poles
        self.height, self.width = height, width
        self.rows, self.columns = -(-height // cells), width // cells
        missing = self.rows * cells - height
        self.before, self.pad = missing // 2, missing - missing // 2

    def cut(self, x):
        """Tiles [B, rows * columns, cells * cells * C]."""
        k, p = self.cells, self.pad
        if p:
            padded = geocyclic(x.permute(0, 3, 1, 2), p, self.poles).permute(0, 2, 3, 1)
            x = padded[:, p - self.before:p - self.before + self.rows * k, p:-p]
        return x.unflatten(1, (self.rows, k)).unflatten(3, (self.columns, k)).transpose(2, 3).flatten(3).flatten(1, 2)

    def join(self, tiles):
        """The inverse of `cut`."""
        k = self.cells
        x = tiles.unflatten(1, (self.rows, self.columns)).unflatten(3, (k, k, -1)).transpose(2, 3)
        return x.flatten(3, 4).flatten(1, 2)[:, self.before:self.before + self.height]

    def distances(self, lat, lon):
        """Arcs between the centres of all tiles in 1000 km."""
        phi, lam = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing='ij')
        point = np.stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)), -1)
        centre = self.cut(torch.from_numpy(point)[None])[0].unflatten(1, (-1, 3)).mean(1)
        centre = F.normalize(centre, dim=1)
        return EARTH * (centre @ centre.T).clamp(-1, 1).arccos().float()


class Block(nn.Module):
    """Attention and a feed-forward layer, each around a normalized residual path.

    Each head favours tiles within its own learned reach, by the penalty
    distance / reach on its logits. The reaches start between 1000 km, the
    surroundings of a tile, and 20000 km, which is the whole globe.
    """

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.ask = nn.Linear(width, 3 * width, bias=False)
        self.answer = nn.Linear(width, width, bias=False)
        self.reach = nn.Parameter(torch.linspace(np.log(NEAREST), np.log(FARTHEST), heads))
        self.norm2 = nn.LayerNorm(width)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)

    def forward(self, x, distance, drop):
        q, k, v = (part.unflatten(-1, (self.heads, -1)).transpose(1, 2) for part in self.ask(self.norm(x)).chunk(3, -1))
        penalty = -distance / self.reach.exp()[:, None, None]
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=penalty.to(q.dtype)[None])
        x = x + self.answer(mixed.transpose(1, 2).flatten(2))
        return x + self.down(F.dropout(F.silu(self.up(self.norm2(x))), drop, training=drop > 0))


class Mesh(nn.Module):
    """What the tiles of a latent field tell its cells. It starts at zero."""

    def __init__(self, width, lat, lon, poles, mesh):
        super().__init__()
        self.tiles = Tiles(len(lat), len(lon), mesh['cells'], poles)
        distance = self.tiles.distances(lat, lon)
        self.register_buffer('distance', distance, persistent=False)
        wide = mesh['channels'] * mesh['cells'] ** 2
        self.few = nn.Linear(width, mesh['channels'], bias=False)
        self.place = nn.Parameter(torch.randn(len(distance), wide) * .05)
        self.blocks = nn.ModuleList(Block(wide, mesh['heads']) for _ in range(mesh['blocks']))
        self.norm = nn.LayerNorm(wide)
        self.back = nn.Linear(mesh['channels'], width, bias=False)
        nn.init.zeros_(self.back.weight)

    def forward(self, x, drop=0.):
        """x and the result are [B,H,W,D]. drop is the dropout rate of the feed-forward layers."""
        tiles = self.tiles.cut(self.few(x)) + self.place
        for block in self.blocks:
            tiles = block(tiles, self.distance, drop)
        return self.back(self.tiles.join(self.norm(tiles)))
