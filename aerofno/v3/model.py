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
from .data import C, LEVELS, _axes, channels
from .experts import HierarchicalMoE
from .noise import Memory, SphereNoise
from .propagator import Propagator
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
                                cfg['top_groups'],cfg['top_experts'],cfg['chunk'],linear,
                                cfg['seasonal_routing'])
        self.moe_gain=nn.Parameter(torch.tensor(.1))

    def forward(self,h,pool,regions,lead,season=None,tilt=None):
        b,n,m,d=h.shape
        x=self.norm(h)
        q,k,v=self.qkv(pool@x.flatten(1,2)+self.token,lead).chunk(3,-1)
        context=((q@k.transpose(-1,-2))*.25).softmax(-1)@v
        update=regions.flatten(0,1)@torch.einsum('brc,rcd->brd',context,self.expert)
        wave=self.wave(x[...,:8].reshape(b*n,m,8)).reshape(b,n,m,8)
        a,c=self.map(x,lead).chunk(2,-1)
        features=torch.cat((x,wave,symmetric(self.index,a),algebraic(self.index,c)),-1)
        shared=h+.5*F.silu(self.project(features,lead))+.15*update.view_as(h)
        residual,aux=self.moe(x,regions,lead,season,tilt)
        return shared+self.moe_gain.tanh()*residual,aux


class SphereForecast(nn.Module):
    """One stochastic transition from two physical states, conditioned on the lead.

    Each call returns one sample of the next state in encoded coordinates. The
    sample is a deterministic function of the two states and of the noise
    fields, so different noise gives different ensemble members. No future
    analysis, ground mask or forecast from a comparator is an input.

    The sample is a first guess plus `prior` times the network output. The
    first guess is the damped persistence rho * x, replaced by a fitted linear
    propagator inside the span of its modes when propagator_modes is positive.
    `prior` is the spread that the first guess leaves per variable.
    `innovation` is the spread of damped persistence. The objective is
    measured in that unit, so it does not change with the first guess.

    With `concepts`, a list of channel names, the network states concepts in
    its middle, after stage B: the mean of each named variable of the next
    state over each of the 12 regions, in encoded units. They are read from
    the regional means of the latent and told to the later stages. The other
    paths remain, so this is a concept layer with a residual path, not a
    strict bottleneck (Koh et al., 2020). `guide` and `known` replace stated
    concepts by given values before the later stages are told.

    With `loops` above one, the two middle stages B and C run that many times
    with the same weights, as one group, while A and D run once: the
    middle-stack looping of Ekbote et al. (2026). A later pass starts from the
    state that entered the first pass and the state that left the previous
    one, each with its own RMS normalization, in equal parts. The concepts are
    stated in the last pass.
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
        # Copies: a buffer must not share memory with the caller's tensor or another network.
        self.register_buffer('static',static.float().clone(memory_format=torch.contiguous_format))
        self.register_buffer('regions',regions.float().clone(memory_format=torch.contiguous_format))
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
        self.register_buffer('prior',(1-self.rho.square()).sqrt())
        self.register_buffer('innovation',(1-self.rho.square()).sqrt(),persistent=False)
        self.register_buffer('tilt',torch.as_tensor(lat,dtype=torch.float32).deg2rad().sin()[:,None]
                             .expand(h,w).contiguous(),persistent=False)
        self.seasonal=cfg['seasonal_routing']
        self.guess=None

        linear=partial(TimeLinear,rank=cfg['rank'],alpha=cfg['alpha'],knot_hours=cfg['knot_hours'])
        self.field=SphereNoise(lat,w,cfg['noise_degree'],cfg['noise_lengths_km'])
        # Zero mode pairs means independent noise at every forecast step.
        self.memory=Memory(self.field.count,cfg['noise_pairs']) if cfg['noise_pairs'] else None
        noisy=partial(TimeLinear,rank=min(cfg['rank'],self.field.count),alpha=cfg['alpha'],
                      knot_hours=cfg['knot_hours'],bias=False)
        # The noise reaches the trunk, where the operators can shape it, and the
        # readout, where it can set the spread directly.
        self.stir=noisy(self.field.count,d)
        self.spark=noisy(self.field.count,2*d)
        for layer in (self.stir,self.spark):
            # Members must differ from the first update on, yet start close together.
            nn.init.normal_(layer.weight,std=.05)
        self.lift=linear(2*C+14,d)
        # Only the layers inside the stages are pruned, so only they carry masks.
        self.stages=nn.ModuleList(Stage(i,cfg,partial(linear,masked=cfg['sparse'])) for i in range(4))
        self.sphere=SphericalOperator(self.harm,lat,w,cfg['degree'])
        self.longwave=linear(self.harm,d)
        self.spatial=nn.Conv2d(d,d,3,groups=4)
        self.mix=linear(d,d)
        self.trace=Trajectory(lat,w,LEVELS)
        self.paths=linear(78,d,bias=False)
        self.spatial2=nn.Conv2d(d,d,3,groups=4)
        self.final=nn.ModuleList([nn.LayerNorm(d),linear(d,2*d),nn.SiLU(),linear(2*d,C)])
        nn.init.normal_(self.final[-1].weight,std=.01)
        nn.init.zeros_(self.final[-1].bias)
        if cfg['propagator_modes']:
            self.guess=Propagator(lat,w,cfg['propagator_degree'],cfg['propagator_modes'])
            # The trunk is told what the propagator already forecasts. It is created
            # last and starts at zero, so the other weights start as without it.
            self.hint=linear(C,d,bias=False)
            nn.init.zeros_(self.hint.weight)
            if 'operator' in stats:
                self.install(stats)
        self.named=list(cfg['concepts'])
        if self.named:
            names=channels()[0]
            if len(set(self.named))!=len(self.named) or any(v not in names for v in self.named):
                raise ValueError('concepts must be distinct channel names')
            n=len(self.named)
            self.register_buffer('chosen',torch.tensor([names.index(v) for v in self.named]),persistent=False)
            # Spread of each concept around the first guess. concepts.fit_scale measures it.
            self.register_buffer('concept_scale',torch.ones(12,n))
            few=partial(TimeLinear,rank=min(cfg['rank'],n),alpha=cfg['alpha'],knot_hours=cfg['knot_hours'])
            # Created last, so the other weights start as without the concept layer.
            self.survey=nn.LayerNorm(d)
            self.concept=few(d,n)
            nn.init.normal_(self.concept.weight,std=.01)
            nn.init.zeros_(self.concept.bias)
            # What the later stages are told starts at zero, so the forecast starts unchanged.
            self.inform=few(n,d,bias=False)
            nn.init.zeros_(self.inform.weight)
        self.loops=cfg['loops']
        if type(self.loops) is not int or not 1<=self.loops<=8:
            raise ValueError('loops must be an integer in 1..8')
        if self.loops>1:
            self.entry_norm=nn.RMSNorm(d)
            self.loop_norm=nn.RMSNorm(d)

    @torch.no_grad()
    def install(self,fitted):
        """Adopt a fitted propagator and the spread that it leaves to the network."""
        if self.guess is None:
            raise ValueError('This architecture has no propagator')
        spread=fitted['spread'].to(self.prior)
        if spread.shape!=self.prior.shape or not spread.isfinite().all() or (spread<=0).any():
            raise ValueError('Invalid spread around the propagator')
        for name in ('modes','feature_scale','operator'):
            buffer,value=getattr(self.guess,name),fitted[name]
            if value.shape!=buffer.shape or not value.isfinite().all():
                raise ValueError(f'Invalid propagator {name}')
            buffer.copy_(value)
        self.prior.copy_(spread)

    def climate(self,calendar):
        if self.background.ndim==3:
            return self.background
        return (calendar@self.background).reshape(-1,C,*self.shape)

    def encode(self,x,calendar):
        return (transform(x)-self.climate(calendar))/self.scale

    def decode(self,z,calendar):
        state=physical(z*self.scale+self.climate(calendar))
        return reconcile_poles(state,self.longitude) if self.poles else state

    def first_guess(self,x,dx):
        """First guess of the next encoded state, and the part of it that the propagator adds.

        x is the encoded present state and dx its change over the last 12 hours.
        """
        # Keep this order of operations. It fixes the order in which a rollout sums the
        # gradients of x, and with it the last bits of every earlier run.
        first=self.rho*x
        if self.guess is None:
            return first,None
        # x - dx is the encoded earlier state.
        change=self.guess(x,x-dx,self.rho)
        return first+change,change

    def regional(self,z):
        """Concepts of encoded states [B,83,H,W]: the regional means [B,12,n] of the named variables."""
        if not self.named:
            raise ValueError('This architecture has no concepts')
        return torch.einsum('rk,bnk->brn',self.pool,z[:,self.chosen].flatten(2))

    def _stencil(self,layer,h):
        x=h.permute(0,3,1,2)
        # Reflect across the pole, not across the final latitude center.
        shift=self.shape[1]//2
        j=1 if self.poles else 0
        bottom=x[:,:,j:j+1].roll(shift,-1)
        top=x[:,:,x.size(2)-1-j:x.size(2)-j].roll(shift,-1)
        x=torch.cat((bottom,x,top),2)
        return layer(torch.cat((x[...,-1:],x,x[...,:1]),3)).permute(0,2,3,1)

    def _stage(self,i,h,lead,season):
        args=(h,self.pool,self.regions,lead,season,self.tilt if self.seasonal else None)
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self.stages[i],*args,use_reentrant=False)
        return self.stages[i](*args)

    def forward(self,old,now,calendar,lead,noise=None,guide=None,known=None):
        """Return the encoded sample [B,83,H,W], the expert balance loss and the concepts.

        noise is [B,K,H,W] from aerofno.v3.noise.Stream. Without it the
        transition is deterministic, which is only meant for inspection.
        The concepts [B,12,n] are those that the network states itself, or
        None without a concept layer. Where the boolean known [B,12,n] is
        true, the later stages are told guide [B,12,n] instead.
        """
        if (old.shape!=now.shape or now.ndim!=4 or now.shape[1:]!=(C,*self.shape)
                or calendar.shape!=(len(now),3,8)):
            raise ValueError('Expected two [B,83,H,W] states and [B,3,8] calendar')
        if noise is not None:
            if noise.shape!=(len(now),self.field.count,*self.shape):
                raise ValueError('Expected one [K,H,W] noise stack per state')
            noise=noise.permute(0,2,3,1)
        if (guide is None)!=(known is None) or (guide is not None and not self.named):
            raise ValueError('guide and known go together and need a concept layer')
        if guide is not None and not (guide.shape==known.shape==(len(now),12,len(self.named))
                                      and known.dtype==torch.bool):
            raise ValueError('Expected guide and boolean known of shape [B,12,concepts]')
        current=transform(now)
        x=(current-self.climate(calendar[:,1]))/self.scale
        dx=x-self.encode(old,calendar[:,0])
        meta=torch.cat((self.static.expand(len(now),-1,-1,-1),
                        calendar[:,2,:,None,None].expand(-1,-1,*self.shape)),1)
        z=torch.cat((x.clamp(-6,6),dx.clamp(-5,5),meta),1)
        h=self.lift(z.permute(0,2,3,1),lead)
        first,change=self.first_guess(x,dx)
        if change is not None:
            h=h+self.hint((change/self.prior).clamp(-5,5).permute(0,2,3,1),lead)
        if noise is not None:
            h=h+self.stir(noise,lead)
        # Annual and semiannual phase of the valid time, for the routers only.
        season=calendar[:,2,1:5] if self.seasonal else None
        h,loss_a=self._stage(0,h,lead,season)
        waves=self.sphere(h[...,:self.harm].permute(0,3,1,2)).permute(0,2,3,1)
        h=h+self.longwave(waves,lead)+.7*self.mix(self._stencil(self.spatial,h),lead)
        entry,stated=h,None
        # One pass must stay the same sequence of operations as before the loop existed:
        # their order fixes the last bits of every earlier run.
        for turn in range(self.loops):
            if turn:
                h=.5*(self.entry_norm(entry)+self.loop_norm(h))
            h,loss=self._stage(1,h,lead,season)
            loss_b=loss_b+loss if turn else loss
            if self.named and turn==self.loops-1:
                # The first guess already implies a value of every concept. The latent adds to it.
                base=self.regional(first)
                stated=base+self.concept_scale*self.concept(self.pool@self.survey(h).flatten(1,2),lead)
                given=stated if guide is None else torch.where(known,guide.to(stated),stated)
                told=((given-base)/self.concept_scale).clamp(-6,6)
                h=h+(self.regions.flatten(0,1)@self.inform(told,lead)).view_as(h)
            if not turn:
                src=self.trace(now,old).flatten(1,2)
                advected=transform(torch.cat((now[:,:5],src),1))[:,5:]
                delta=(advected-current[:,5:])/self.scale[5:]
                moved=.32*self.paths(delta.clamp(-3,3).permute(0,2,3,1),lead)
            h=h+moved
            h,loss=self._stage(2,h,lead,season)
            loss_c=loss_c+loss if turn else loss
        if self.loops>1:
            loss_b,loss_c=loss_b/self.loops,loss_c/self.loops
        h=h+.6*self._stencil(self.spatial2,F.silu(h))
        h,loss_d=self._stage(3,h,lead,season)
        norm,expand,activation,readout=self.final
        hidden=expand(norm(h),lead)
        if noise is not None:
            hidden=hidden+self.spark(noise,lead)
        delta=readout(activation(hidden),lead).permute(0,3,1,2)
        return first+self.prior*delta,(loss_a+loss_b+loss_c+loss_d)*.25,stated
