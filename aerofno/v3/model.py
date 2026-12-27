"""QuarterFNO V3: four spherical/transport stages with hierarchical local experts."""
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..atlas_sphere import SphericalOperator, Trajectory
from ..quarter import RingKernel, algebraic, symmetric
from .codec import area_weights, physical, reconcile_poles, transform
from .data import C, LEVELS, _axes
from .experts import HierarchicalMoE
from .temporal import TimeLinear


class Stage(nn.Module):
    """A-D keep Atlas's regional attention and manifold parametrizations."""
    def __init__(self, index, cfg, linear):
        super().__init__()
        self.index=index
        d=cfg['width']
        self.norm=nn.LayerNorm(d)
        self.token=nn.Parameter(torch.randn(12,d)*.05)
        self.qkv=linear(d,48)
        self.expert=nn.Parameter(torch.randn(12,16,d)*.05)
        self.wave=RingKernel(8,cfg['modes'])
        self.map=linear(d,12)
        self.project=linear(d+20,d)
        self.moe=HierarchicalMoE(d,cfg['hidden'],cfg['groups'],cfg['experts'],
                                cfg['top_groups'],cfg['top_experts'],cfg['chunk'],linear)
        self.moe_gain=nn.Parameter(torch.tensor(.1))

    def forward(self,h,pool,regions,lead):
        b,n,m,d=h.shape
        x=self.norm(h)
        q,k,v=self.qkv(pool@x.flatten(1,2)+self.token,lead).chunk(3,-1)
        context=((q@k.transpose(-1,-2))*.25).softmax(-1)@v
        update=regions.flatten(0,1)@torch.einsum('brc,rcd->brd',context,self.expert)
        wave=self.wave(x[...,:8].reshape(b*n,m,8)).reshape(b,n,m,8)
        a,c=self.map(x,lead).chunk(2,-1)
        features=torch.cat((x,wave,symmetric(self.index,a),algebraic(self.index,c)),-1)
        shared=h+.5*F.silu(self.project(features,lead))+.15*update.view_as(h)
        residual,aux=self.moe(x,regions,lead)
        return shared+self.moe_gain.tanh()*residual,aux


class SphereForecast(nn.Module):
    """One transition from two physical states, conditioned on the absolute lead.

    The two output fields describe a normal distribution in encoded coordinates.
    No future analysis, ground mask or forecast from a comparator is an input.
    """
    def __init__(self,cfg,lat,lon,static,regions,stats):
        super().__init__()
        lat,lon=_axes(lat,lon)
        h,w=self.shape=(len(lat),len(lon))
        self.arch=dict(cfg)
        self.poles=bool(np.isclose(lat[0],-90.,rtol=0,atol=2e-5))
        self.use_checkpoint=cfg['checkpoint_stages']
        d=cfg['width']
        self.harm=cfg['harmonics']
        if d<8 or d%4 or not 1<=self.harm<=d or not 1<=cfg['modes']<=w//2+1:
            raise ValueError('Invalid latent width, spherical channels or longitude modes')
        if static.shape!=(6,h,w) or regions.shape!=(h,w,12):
            raise ValueError('Misaligned grid metadata')
        self.register_buffer('latitude',torch.as_tensor(lat,dtype=torch.float64).clone())
        self.register_buffer('longitude',torch.as_tensor(lon,dtype=torch.float64).clone())
        self.register_buffer('static',static.float().contiguous())
        self.register_buffer('regions',regions.float().contiguous())
        self.register_buffer('area',area_weights(lat,w),persistent=False)
        weighted=self.regions.flatten(0,1).T*self.area.flatten()
        self.register_buffer('pool',weighted/weighted.sum(1,keepdim=True).clamp_min(1e-12),persistent=False)
        for name in ('background','scale','rho'):
            self.register_buffer(name,stats[name].detach().float().clone())
        if self.background.shape not in [(C,1,1),(8,C*h*w)]:
            raise ValueError('Invalid constant or harmonic climatology')
        if self.scale.shape!=(C,1,1) or self.rho.shape!=(C,1,1):
            raise ValueError('Need one anomaly scale and lag coefficient per variable')
        if (not self.background.isfinite().all() or not self.scale.isfinite().all()
                or not self.rho.isfinite().all() or (self.scale<=0).any() or (self.rho.abs()>=1).any()):
            raise ValueError('Invalid normalization statistics')
        self.register_buffer('prior',(1-self.rho.square()).sqrt(),persistent=False)
        self.register_buffer('noise_factor',torch.eye(C))
        self.register_buffer('noise_ready',torch.tensor(False))

        linear=partial(TimeLinear,rank=cfg['rank'],alpha=cfg['alpha'],knot_hours=cfg['knot_hours'])
        self.lift=linear(2*C+14,d)
        self.stages=nn.ModuleList(Stage(i,cfg,linear) for i in range(4))
        self.sphere=SphericalOperator(self.harm,lat,w,cfg['degree'])
        self.longwave=linear(self.harm,d)
        self.spatial=nn.Conv2d(d,d,3,groups=4)
        self.mix=linear(d,d)
        self.trace=Trajectory(lat,w,LEVELS)
        self.paths=linear(78,d,bias=False)
        self.spatial2=nn.Conv2d(d,d,3,groups=4)
        self.final=nn.ModuleList([nn.LayerNorm(d),linear(d,2*d),nn.SiLU(),linear(2*d,2*C)])
        nn.init.normal_(self.final[-1].weight,std=.01)
        nn.init.zeros_(self.final[-1].bias)

    def climate(self,calendar):
        if self.background.ndim==3:
            return self.background
        return (calendar@self.background).reshape(-1,C,*self.shape)

    def encode(self,x,calendar):
        return (transform(x)-self.climate(calendar))/self.scale

    def decode(self,z,calendar):
        state=physical(z*self.scale+self.climate(calendar))
        return reconcile_poles(state,self.longitude) if self.poles else state

    def _stencil(self,layer,h):
        x=h.permute(0,3,1,2)
        # Reflect across the pole, not across the final latitude center.
        shift=self.shape[1]//2
        j=1 if self.poles else 0
        bottom=x[:,:,j:j+1].roll(shift,-1)
        top=x[:,:,x.size(2)-1-j:x.size(2)-j].roll(shift,-1)
        x=torch.cat((bottom,x,top),2)
        return layer(torch.cat((x[...,-1:],x,x[...,:1]),3)).permute(0,2,3,1)

    def _stage(self,i,h,lead):
        args=(h,self.pool,self.regions,lead)
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self.stages[i],*args,use_reentrant=False)
        return self.stages[i](*args)

    def forward(self,old,now,calendar,lead):
        if (old.shape!=now.shape or now.ndim!=4 or now.shape[1:]!=(C,*self.shape)
                or calendar.shape!=(len(now),3,8)):
            raise ValueError('Expected two [B,83,H,W] states and [B,3,8] calendar')
        current=transform(now)
        x=(current-self.climate(calendar[:,1]))/self.scale
        dx=x-self.encode(old,calendar[:,0])
        meta=torch.cat((self.static.expand(len(now),-1,-1,-1),
                        calendar[:,2,:,None,None].expand(-1,-1,*self.shape)),1)
        z=torch.cat((x.clamp(-6,6),dx.clamp(-5,5),meta),1)
        h=self.lift(z.permute(0,2,3,1),lead)
        h,loss_a=self._stage(0,h,lead)
        waves=self.sphere(h[...,:self.harm].permute(0,3,1,2)).permute(0,2,3,1)
        h=h+self.longwave(waves,lead)+.7*self.mix(self._stencil(self.spatial,h),lead)
        h,loss_b=self._stage(1,h,lead)
        src=self.trace(now,old).flatten(1,2)
        advected=transform(torch.cat((now[:,:5],src),1))[:,5:]
        delta=(advected-current[:,5:])/self.scale[5:]
        h=h+.32*self.paths(delta.clamp(-3,3).permute(0,2,3,1),lead)
        h,loss_c=self._stage(2,h,lead)
        h=h+.6*self._stencil(self.spatial2,F.silu(h))
        h,loss_d=self._stage(3,h,lead)
        norm,expand,activation,readout=self.final
        raw=readout(activation(expand(norm(h),lead)),lead)
        delta,spread=raw.permute(0,3,1,2).chunk(2,1)
        mu=self.rho*x+self.prior*delta
        sd=self.prior*(.06+F.softplus(spread))
        return mu,sd,(loss_a+loss_b+loss_c+loss_d)*.25
