"""Differentiable state transformations and train-only normalization."""
from functools import partial

import numpy as np
import torch
from .data import C,READERS,clock,read_ahead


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


def _pairs(archive,ids,device):
    """Yield two consecutive transformed-ready analyses and their calendar terms."""
    def read(i):
        pair=torch.from_numpy(np.array(archive.state[i-1:i+1],copy=True))
        if not torch.isfinite(pair).all():
            raise ValueError('Nonfinite training analysis')
        return pair,clock(archive.time[i-1:i+1]).double()
    for pair,terms in read_ahead((partial(read,i) for i in ids),READERS):
        yield pair.to(device),terms.to(device)


def _climatology(archive,ids,device):
    """Least-squares fit of the eight calendar terms at every cell: [8,C,H,W]."""
    h,w=len(archive.lat),len(archive.lon)
    gram=torch.zeros(8,8,dtype=torch.float64,device=device)
    moment=torch.zeros(8,C,h,w,dtype=torch.float64,device=device)
    for pair,terms in _pairs(archive,ids,device):
        gram+=terms.T@terms
        for block in range(0,h,16):
            sl=slice(block,block+16)
            moment[:,:,sl]+=torch.einsum('tf,tchw->fchw',terms,transform(pair[:,:,sl]).double())
    if not torch.linalg.cond(gram.cpu())<1e4:
        raise ValueError('The sampled training frames do not resolve the annual and 00/12 UTC cycles. '
                         'Train on at least one full year or set training.climatology to "constant"')
    return torch.linalg.solve(gram,moment.flatten(1)).unflatten(1,(C,h,w))


@torch.no_grad()
def fit_stats(archive,ids,count,harmonic=False,device='cpu'):
    """Background, anomaly scale and 12 h lag correlation, from training pairs only.

    The background is one constant per channel, or with harmonic=True a
    climatology per grid cell: the annual and semiannual cycle and the
    00/12 UTC difference with its annual cycle, as given by data.clock.
    The scale and the lag correlation of the anomalies are one value per
    channel. A harmonic background takes 8 values per cell and channel.
    The sums are taken on `device`, which needs float64. The result is on the host.
    """
    ids=ids[np.linspace(0,len(ids)-1,min(len(ids),count),dtype=int)]
    w=area_weights(archive.lat,len(archive.lon)).double().to(device)
    w=w/w.sum()
    beta=_climatology(archive,ids,device) if harmonic else None
    sums=torch.zeros(5,C,dtype=torch.float64,device=device)
    for pair,terms in _pairs(archive,ids,device):
        # Sum over strips to avoid multiple full-resolution float64 copies.
        for block in range(0,len(archive.lat),16):
            sl=slice(block,block+16)
            both=transform(pair[:,:,sl]).double()
            if harmonic:
                both=both-torch.einsum('tf,fchw->tchw',terms,beta[:,:,sl])
            x,y=both.unbind(0)
            weight=w[0,:,sl]
            for row,v in zip(sums,(x,y,x*x,y*y,x*y)):
                row.add_((v*weight).sum((-2,-1)))
    x,y,xx,yy,xy=sums/len(ids)
    mean=(x+y)*.5
    var=((xx+yy)*.5-mean.square()).clamp_min(1e-12)
    rho=((xy-x*y)/((xx-x*x).clamp_min(1e-12)*(yy-y*y).clamp_min(1e-12)).sqrt()).clamp(.01,.997)
    background=beta.flatten(1).float() if harmonic else mean.float()[:,None,None]
    return {'background':background.cpu(),'scale':var.sqrt().float()[:,None,None].cpu(),
            'rho':rho.float()[:,None,None].cpu()}
