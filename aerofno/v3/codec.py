"""Differentiable state transformations and train-only normalization."""
import numpy as np
import torch
from .data import C


def area_weights(lat,width):
    """Integrate each latitude band including the two possible polar cap rows."""
    phi=torch.as_tensor(lat,dtype=torch.float64).deg2rad()
    if phi.ndim!=1 or len(phi)<3 or not (phi.diff()>0).all() or phi.abs().max()>np.pi/2:
        raise ValueError('Expected ascending global latitudes')
    edges=torch.cat((phi.new_tensor([-np.pi/2]),.5*(phi[1:]+phi[:-1]),phi.new_tensor([np.pi/2])))
    rows=edges.sin().diff()/(2*width)
    return rows.float().view(1,1,-1,1).expand(1,1,-1,width).contiguous()


def transform(x):
    # Keep the derivative finite at a dry cell, including under recurrent training.
    def root(v):
        return torch.where(v>0,(1000*v).clamp_min(1e-10).sqrt(),0.)
    return torch.cat((x[:,:4],root(x[:,4:5]),x[:,5:18],root(x[:,18:31]),x[:,31:]),1)


def physical(x):
    # Out-of-place operations preserve the autograd graph across forecast steps.
    return torch.cat((
        x[:,:1].clamp(160,345),x[:,1:2].clamp(82000,111000),x[:,2:4].clamp(-110,110),
        x[:,4:5].clamp(0,30).square()*.001,x[:,5:18].clamp(145,340),
        x[:,18:31].clamp(0,7).square()*.001,x[:,31:57].clamp(-180,180),
        x[:,57:70],x[:,70:].clamp(-10,10)
    ),1)


def reconcile_poles(x, longitude, *, single_draw=False):
    """One scalar or horizontal vector per geographic pole.

    For physical states average the two polar rings in the tangent frame of
    the prime meridian. For unit Gaussian innovations use only the draw at
    longitude zero so that collapsing a ring does not destroy its variance.
    """
    rows = x[:, :, [0, -1], :]
    angle = longitude.to(x).deg2rad()
    c, s = angle.cos(), angle.sin()
    s = s * x.new_tensor([-1., 1.]).view(1, 1, 2, 1)

    def common(field):
        if single_draw:
            return field[..., :1]
        return field.mean(-1, keepdim=True)

    def wind(u, v, limit):
        east = common(c*u - s*v)
        north = common(s*u + c*v)
        if not single_draw:
            speed = (east.square()+north.square()).clamp_min(limit**2).sqrt()
            east, north = east*(limit/speed), north*(limit/speed)
        return c*east + s*north, -s*east + c*north

    def scalars(block):
        return common(block).expand_as(block)

    u10, v10 = wind(rows[:, 2:3], rows[:, 3:4], 110)
    u, v = wind(rows[:, 31:44], rows[:, 44:57], 180)
    rings = torch.cat((scalars(rows[:, :2]), u10, v10, scalars(rows[:, 4:31]),
                       u, v, scalars(rows[:, 57:])), 1)
    return torch.cat((rings[:, :, :1], x[:, :, 1:-1], rings[:, :, 1:]), 2)


@torch.no_grad()
def fit_stats(archive,ids,count):
    """Constant per-channel background for new grids, from training pairs only."""
    ids=ids[np.linspace(0,len(ids)-1,min(len(ids),count),dtype=int)]
    w=area_weights(archive.lat,len(archive.lon)).double()
    w=w/w.sum()
    sums=torch.zeros(5,C,dtype=torch.float64)
    for i in ids:
        pair=torch.from_numpy(np.array(archive.state[i-1:i+1],copy=True))
        if not torch.isfinite(pair).all():
            raise ValueError('Nonfinite training analysis')
        # Sum over strips to avoid multiple full-resolution float64 copies.
        for block in range(0,len(archive.lat),16):
            sl=slice(block,block+16)
            x,y=transform(pair[:,:,sl]).double().unbind(0)
            weight=w[0,:,sl]
            for row,v in zip(sums,(x,y,x*x,y*y,x*y)):
                row.add_((v*weight).sum((-2,-1)))
    x,y,xx,yy,xy=sums/len(ids)
    mean=(x+y)*.5
    var=((xx+yy)*.5-mean.square()).clamp_min(1e-12)
    rho=((xy-x*y)/((xx-x*x).clamp_min(1e-12)*(yy-y*y).clamp_min(1e-12)).sqrt()).clamp(.01,.997)
    return {'background':mean.float()[:,None,None],'scale':var.sqrt().float()[:,None,None],
            'rho':rho.float()[:,None,None]}
