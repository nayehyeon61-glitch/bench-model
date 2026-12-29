"""QuarterFNO V3: four spherical/transport stages with hierarchical local experts."""
from copy import deepcopy
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..atlas_sphere import SphericalOperator, Trajectory
from ..quarter import RingKernel, algebraic, symmetric
from .cells import CellPropagator
from .codec import area_weights, physical, reconcile_poles, transform
from .data import C, LEVELS, RELIEF, _axes, channels, clock
from .detail import Detail, halves
from .dynamics import full_products
from .flow import NUMBERS, Flow
from .experts import Addition, Generator, HierarchicalMoE, Modulation, Rest, WideLayer
from .links import Links, blocks
from .local import LocalPropagator, geocyclic
from .mesh import Mesh, settings as mesh_settings
from .noise import Memory, SphereNoise
from .propagator import Propagator
from .scales import FineCore, make_core
from .temporal import TimeLinear
from .turbulence import Eddies, Signs


class Stage(nn.Module):
    """A-D keep Atlas's regional attention and manifold parametrizations.

    The routed trunk sends every token through a few of its narrow experts.
    The dense trunk has one wide layer that every token uses in full, and
    region, season and noise act on the normalized latent instead: see
    Modulation. Matrix products then dominate the cost, not the dispatch.

    With local_kernel above zero, a convolution of that size reads a few
    projected channels around every cell before the operators and the wide
    layer or the experts see it.
    """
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
        self.dense=cfg['trunk']=='dense'
        if self.dense:
            hidden=cfg['hidden']
            # A list gives every stage a width of its own, as the division of units makes it (growth.py).
            self.wide=WideLayer(d,hidden[index] if isinstance(hidden,list) else hidden,linear,cfg['signals'])
            noises=len(cfg['noise_lengths_km'])
            few=partial(linear,rank=min(cfg['rank'],noises),bias=False)
            self.modulation=Modulation(d,noises,cfg['seasonal_routing'],few)
        else:
            self.moe=HierarchicalMoE(d,cfg['hidden'],cfg['groups'],cfg['experts'],
                                    cfg['top_groups'],cfg['top_experts'],cfg['chunk'],linear,
                                    cfg['seasonal_routing'])
        self.moe_gain=nn.Parameter(torch.tensor(.1))
        self.near=self.links=self.mesh=None

    def reach(self,width,kernel,poles):
        """Add the local mixing. It starts at zero, so the stage starts as without it."""
        self.poles=poles
        self.few=nn.Linear(width,min(32,width),bias=False)
        self.near=nn.Conv2d(self.few.out_features,width,kernel,bias=False)
        nn.init.zeros_(self.near.weight)

    def forward(self,h,pool,regions,lead,season=None,tilt=None,noise=None,globe=None,signals=None,drop=0.):
        b,n,m,d=h.shape
        x=self.norm(h)
        if self.dense:
            x=self.modulation(x,regions,lead,season,tilt,noise)
        if self.near is not None:
            padded=geocyclic(self.few(x).permute(0,3,1,2),self.near.kernel_size[0]//2,self.poles)
            x=x+self.near(padded).permute(0,2,3,1)
        if self.links is not None:
            x=x+self.links(x,*globe)
        if self.mesh is not None:
            x=x+self.mesh(x,drop)
        q,k,v=self.qkv(pool@x.flatten(1,2)+self.token,lead).chunk(3,-1)
        context=((q@k.transpose(-1,-2))*.25).softmax(-1)@v
        update=regions.flatten(0,1)@torch.einsum('brc,rcd->brd',context,self.expert)
        wave=self.wave(x[...,:8].reshape(b*n,m,8)).reshape(b,n,m,8)
        a,c=self.map(x,lead).chunk(2,-1)
        features=torch.cat((x,wave,symmetric(self.index,a),algebraic(self.index,c)),-1)
        shared=h+.5*F.silu(self.project(features,lead))+.15*update.view_as(h)
        if self.dense:
            # No routing, hence no balance loss.
            return shared+self.moe_gain.tanh()*self.wide(x,lead,signals,drop),h.new_zeros(())
        residual,aux=self.moe(x,regions,lead,season,tilt)
        return shared+self.moe_gain.tanh()*residual,aux


class Twin(nn.Module):
    """A further set of the trained layers of a network, which starts as a copy of them."""
    def __init__(self,net):
        super().__init__()
        for name in net.trained():
            setattr(self,name,deepcopy(getattr(net,name)))


class SphereForecast(nn.Module):
    """One stochastic transition from two physical states, conditioned on the lead.

    Each call returns one sample of the next state in encoded coordinates. The
    sample is a deterministic function of the two states and of the noise
    fields, so different noise gives different ensemble members. No future
    analysis, ground mask or forecast from a comparator is an input.

    The sample is a first guess plus `prior` times the network output. The
    first guess is the damped persistence rho * x, replaced by a fitted linear
    propagator inside the span of its modes when propagator_modes is positive,
    and corrected at every cell by a fitted local regression when
    local_components is positive, and by one of its own for every cell when
    cell_components is positive. With core_truncation positive, both kinds of
    regressions also read the forecast of a dynamical core, less its mean
    error, and the network is told how far that forecast departs from the
    first guess.
    `prior` is the spread that the first guess leaves per variable, and per
    cell with cell corrections.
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

    With `signals` above zero a small Generator chooses for every cell of the
    globe, from the weather, the place, the season and the noise there, how
    loud every hidden unit of the dense trunk is. With `signs` it also reads how
    active the processes are that make turbulence, at the start and in the
    first guess of the end.

    With `grain` above zero every member of an ensemble draws that many random
    values for every cell and step. The Generator reads them, so the members
    are copies of one network whose weights chance has transformed cell by
    cell, and they differ at the scale of the grid, where the smooth noise
    fields have no power. With `rest` above zero a network of that many
    features adds, from the same grains, the spread that these copies leave
    unexplained (aerofno.v3.experts.Rest).

    With `extra` above zero the forecast has one more term of that many hidden
    units, which reads the latent field before the readout, the inputs of the
    trunk and the signs. A search that is rewarded for the error it explains
    on days that trained nothing generates its weights (aerofno.v3.meta).

    With `core_flow` above zero, a velocity network of that width, every
    member draws the fine part inside the cells that the estimate of
    `core_detail` leaves open, from its law given the cell means
    (aerofno.v3.flow), and its core starts from that draw. This applies from
    the second step on. At the issue time an archive holds the forecast of
    the core from the analysis of the fine part, which leaves nothing to draw.

    With `fine` the Generator is told the fine part from which the core
    started, beyond the estimate: at the issue time what the analysis on
    finer cells holds (`inside`), afterwards what the flow drew for the
    member. So the network that a member passes through in a cell is made
    for the fine part of that cell, which is the truth once and a sample of
    its law from then on.

    With `eddies` above zero that many channels carry the small scales of the
    latent field, those beyond total wavenumber `eddy_degree`, through the 12
    hours in `eddy_steps` short steps, between stages B and C.

    With `mesh` every stage has a transformer on tiles of cells that spans the
    globe (aerofno.v3.mesh). A grid much finer than 5.6 degrees needs it,
    because the convolutions there reach less far.

    With `networks` above one there are that many sets of trained layers
    around one first guess. The forecast blends what they add to it. `share`
    holds the part of each of them, per variable and cell. Together the parts
    are one everywhere. aerofno.v3.controller makes such models.
    """
    def __init__(self,cfg,lat,lon,static,regions,stats,relief=None):
        super().__init__()
        lat,lon=_axes(lat,lon)
        h,w=self.shape=(len(lat),len(lon))
        self.arch=dict(cfg)
        self.poles=bool(np.isclose(lat[0],-90.,rtol=0,atol=2e-5))
        self.use_checkpoint=cfg['checkpoint_stages']
        # Share of the hidden units that a training update without noise leaves out. The trainer sets it.
        self.drop=0.
        if cfg['trunk'] not in ('routed','dense') or cfg['precision'] not in ('float32','bf16'):
            raise ValueError("trunk must be 'routed' or 'dense' and precision 'float32' or 'bf16'")
        # Half precision covers the trunk only. The first guess and the readout stay in float32.
        self.half=cfg['precision']=='bf16'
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
        self.guess=self.local=self.cells=self.core=self.detail=self.flow=None
        self.register_buffer('relief',None)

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
        if cfg['local_components']:
            if self.guess is None:
                raise ValueError('The local first guess corrects a propagator: set propagator_modes')
            self.local=LocalPropagator(lat,w,cfg['local_components'],cfg['local_passes'],self.poles,
                                       bool(cfg['core_truncation']))
        if cfg['cell_components']:
            if self.local is None:
                raise ValueError('The cell corrections follow the local first guess: set local_components')
            self.cells=CellPropagator(lat,w,cfg['cell_components'],cfg['cell_around'],self.poles,
                                      bool(cfg['core_truncation']))
            # What the first guess leaves to the network then differs from cell to cell.
            self.prior=self.prior.expand(C,h,w).clone()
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
        kernel=cfg['local_kernel']
        if type(kernel) is not int or kernel<0 or (kernel and (kernel%2==0 or kernel<3 or kernel//2>=h)):
            raise ValueError('local_kernel must be zero or an odd size of at least three cells')
        if kernel:
            for stage in self.stages:
                stage.reach(d,kernel,self.poles)
        if cfg['links']:
            pool,distance=blocks(lat,lon,self.area.expand(1,1,h,w)[0,0])
            self.register_buffer('block_pool',pool,persistent=False)
            self.register_buffer('block_distance',distance,persistent=False)
            for stage in self.stages:
                stage.links=Links(d,cfg['links'],len(pool))
        mesh=mesh_settings(cfg)
        if mesh:
            for stage in self.stages:
                stage.mesh=Mesh(d,lat,lon,self.poles,mesh)
        if cfg['places']:
            if not self.stages[0].dense:
                raise ValueError("places belong to the modulation of the 'dense' trunk")
            for stage in self.stages:
                stage.modulation.locate(h*w,cfg['places'])
        if cfg['core_truncation']:
            if self.local is None:
                raise ValueError('The core enters through the local first guess: set local_components')
            self.core=make_core(cfg,lat,w,RELIEF*self.static[5],relief)
            if isinstance(self.core,FineCore) and relief is not None:
                self.relief=self.core.relief.clone()
            # Mean error of the core at every cell over the year and at 00 and 12 UTC, in encoded units.
            self.register_buffer('drift',torch.zeros(8,C*h*w))
            self.advice=linear(C,d,bias=False)
            nn.init.zeros_(self.advice.weight)
        if cfg['core_detail']:
            if not isinstance(self.core,FineCore):
                raise ValueError('core_detail estimates what a core beyond the grid starts from: raise core_truncation')
            self.core.read_finer(halves(lat),2*w)
            self.detail=Detail(lat,w,cfg['core_detail']).requires_grad_(False)
        if cfg['core_flow']:
            if self.detail is None:
                raise ValueError('core_flow draws what the estimate of the fine part leaves: set core_detail')
            self.flow=Flow(h,self.detail.known,cfg['core_flow']).requires_grad_(False)
        # Channels of chance per cell that the noise carries for the flow, after the fields and the grain.
        self.chance=NUMBERS if self.flow is not None else 0
        self.generator=self.signs=self.eddies=self.rest=self.extra=None
        self.grain=cfg['grain']
        # Whether the Generator is told the fine part inside the cells.
        self.fine=bool(cfg['fine'])
        if self.fine and not (cfg['signals'] and self.detail is not None):
            raise ValueError('fine tells the Generator the fine part inside the cells: set signals and core_detail')
        if bool(self.grain)!=bool(cfg['signals'] or cfg['rest']) and (self.grain or cfg['rest']):
            raise ValueError('The grain of chance is read by the Generator or the rest network: set grain with signals or rest')
        if cfg['signs']:
            if not (cfg['signals'] or cfg['rest'] or cfg['extra']):
                raise ValueError('The signs of turbulence speak to the Generator, the rest network or an added term: '
                                 'set signals, rest or extra')
            self.signs=Signs(lat,w,RELIEF*self.static[5])
        if cfg['extra']:
            self.extra=Addition(d+2*C+14+4*len(Signs.NAMES)*bool(cfg['signs']),C,cfg['extra'])
        if cfg['rest']:
            self.rest=Rest(d,C,self.grain,2*len(Signs.NAMES) if cfg['signs'] else 0,cfg['rest'])
        if cfg['signals']:
            if not self.stages[0].dense:
                raise ValueError("signals reach the hidden units of the 'dense' trunk")
            self.generator=Generator(d,cfg['signals'],linear,2*len(Signs.NAMES) if cfg['signs'] else 0,self.grain,
                                     NUMBERS if cfg['fine'] else 0)
        if cfg['eddies']:
            if self.loops>1:
                raise ValueError('The eddies are carried between the stages B and C, which must run once')
            self.eddies=Eddies(lat,lon,d,cfg['eddies'],cfg['eddy_steps'],cfg['eddy_degree'],self.poles,linear)
        self.twins=nn.ModuleList()
        if type(cfg['networks']) is not int or cfg['networks']<1 or (cfg['networks']>1 and self.named):
            raise ValueError('networks must be a positive integer, and one of them with a concept layer')
        if cfg['networks']>1:
            self.twins.extend([Twin(self) for _ in range(cfg['networks']-1)])
            self.register_buffer('share',torch.full((cfg['networks'],C,h,w),1/cfg['networks']))

    def trained(self):
        """Names of the submodules that every network of a blend has for itself. They share the memory of the noise."""
        return [name for name,part in self.named_children()
                if name not in ('memory','twins','detail','flow') and next(part.parameters(),None) is not None]

    @torch.no_grad()
    def install(self,fitted):
        """Adopt a fitted propagator and the spread that it leaves to the network."""
        if self.guess is None:
            raise ValueError('This architecture has no propagator')
        self._adopt(self.guess,'propagator',('modes','feature_scale','operator'),fitted)

    def _adopt(self,part,label,names,fitted):
        spread=fitted['spread'].to(self.prior)
        if spread.shape not in ((C,1,1),self.prior.shape) or not spread.isfinite().all() or (spread<=0).any():
            raise ValueError(f'Invalid spread around the {label}')
        for name in names:
            buffer,value=getattr(part,name),fitted[name]
            if value.shape!=buffer.shape or not value.isfinite().all():
                raise ValueError(f'Invalid {label} {name}')
            buffer.copy_(value)
        self.prior.copy_(spread)

    @torch.no_grad()
    def install_local(self,fitted):
        """Adopt a fitted local correction and the spread that it leaves to the network."""
        if self.local is None:
            raise ValueError('This architecture has no local first guess')
        self._adopt(self.local,'local',('axes',*(f'weight{p}' for p in range(len(self.local.counts)))),fitted)

    @torch.no_grad()
    def install_cells(self,fitted):
        """Adopt fitted corrections of single cells and the spread that they leave in each of them."""
        if self.cells is None:
            raise ValueError('This architecture has no cell corrections')
        self._adopt(self.cells,'cell',('axes','weight'),fitted)

    @full_products()
    def climate(self,calendar):
        if self.background.ndim==3:
            return self.background
        return (calendar@self.background).reshape(-1,C,*self.shape)

    def encode(self,x,calendar):
        return (transform(x)-self.climate(calendar))/self.scale

    def decode(self,z,calendar):
        state=physical(z*self.scale+self.climate(calendar))
        return reconcile_poles(state,self.longitude) if self.poles else state

    def carried(self,old,now):
        """Encoded change of the 78 upper-air fields if the extrapolated wind carries them on for 12 hours."""
        current=transform(now)
        src=self.trace(now,old).flatten(1,2)
        advected=transform(torch.cat((now[:,:5],src),1))[:,5:]
        return (advected-current[:,5:])/self.scale[5:]

    def stored_outlook(self,archive,ids):
        """The core forecasts that the archive holds for the analyses `ids`, or None."""
        if self.core is None:
            return None
        ahead=archive.stored_outlook(ids)
        return None if ahead is None else ahead.to(self.area.device)

    def stored_inside(self,archive,finer,ids):
        """What the analyses `ids` hold inside the cells beyond the estimate, or None.

        finer is an archive of the same analyses on cells of half the size,
        from which the stored forecasts of the core in `archive` started. The
        result is None for a network whose Generator does not read the fine
        part. One that does must be given the archive.
        """
        if not self.fine:
            return None
        if finer is None:
            raise ValueError('The Generator of this network reads the fine part inside the cells: '
                             'it needs the analyses on finer cells (--fine)')
        if (archive.outlook_settings or {}).get('start')!=f'{len(finer.lat)}x{len(finer.lon)} cells':
            raise ValueError('The stored forecasts of the core did not start from these analyses on finer cells')
        ids,device=np.atleast_1d(ids),self.area.device
        now=torch.from_numpy(np.array(archive.state[ids])).to(device)
        whole=torch.from_numpy(np.array(finer.state[finer.index(archive.time[ids])])).to(device)
        return self.inside(now,clock(archive.time[ids]).to(device),whole)

    @torch.no_grad()
    @full_products()
    def started(self,now,season,chance=None,finer=None,amount=1.):
        """Physical forecast of the core from the state now, whose calendar terms are season, and the fine part of its start.

        Of the scales inside the cells the core knows what the detail module
        estimates, if there is one. With chance [B,H,W,N] and a flow, every
        state also gets a draw of what the estimate leaves, so that members
        with the same cell means start the core from different fine parts.

        finer [B,83,2H,2W] is an analysis of `now` on cells of half the size.
        The core then starts from the analysis, and a draw is added to it
        `amount` times: the doubt about the inside of the cells that remains
        at the issue time.

        The second result [B,H,W,N] is what the start holds inside the cells
        beyond the estimate, in units of the size of its numbers. It is None
        if the start is the estimate alone.
        """
        if self.detail is None:
            return self.core(now,finer),None
        numbers,known=self.detail.estimate(self.encode(now,season).float(),season)
        drawn=None
        if self.flow is not None and chance is not None:
            drawn=self.flow(chance,known)
        if finer is None:
            if drawn is not None:
                numbers=numbers+drawn
            return self.core(now,self.detail.start(self.core,now,numbers)),drawn
        beyond=self.inside(now,season,finer)
        if drawn is not None and amount:
            beyond=beyond+amount*drawn
            finer=finer.clone()
            finer[:,5:5+NUMBERS//3]+=self.detail.field(amount*drawn.float())
        return self.core(now,finer),beyond

    def run_core(self,now,season,chance=None):
        """The forecast of the core alone, as `started` gives it."""
        return self.started(now,season,chance)[0]

    @torch.no_grad()
    @full_products()
    def inside(self,now,season,finer):
        """What an analysis on finer cells holds inside the cells beyond the estimate of the fine part.

        finer [B,83,2H,2W] is the state now on cells of half the size. The
        result [B,H,W,N] is in units of the size of the numbers, like a draw
        of the flow, which stands in for it where no analysis exists.
        """
        if self.detail is None:
            raise ValueError('Only a network with core_detail describes the inside of its cells')
        with torch.autocast(now.device.type,enabled=False):
            fine=finer[:,5:5+NUMBERS//3].float()-self.core.smooth(now.float())
            true=self.detail.split(fine).permute(0,2,3,1)/self.detail.size
            return true-self.detail.estimate(self.encode(now,season).float(),season)[0]

    @full_products()
    def encoded_outlook(self,ahead,calendar):
        """The physical forecast of the core in encoded coordinates, less its mean error."""
        return self.encode(ahead,calendar[:,2])-(calendar[:,2]@self.drift).view_as(ahead)

    def outlook(self,now,calendar,ahead=None,chance=None):
        """Encoded forecast of the core less its mean error, or None without a core.

        ahead is the physical forecast of the core from the state now, where
        that is known already. Otherwise the core runs, with chance if given.
        """
        if self.core is None:
            return None
        with torch.no_grad():
            ahead=self.run_core(now,calendar[:,1],chance) if ahead is None else ahead
            return self.encoded_outlook(ahead,calendar)

    def _local_inputs(self,old,now,calendar,x,dx,guess,outlook=None):
        def follow(forecast):
            # Trajectories extrapolate from a pair of states. This earlier state makes
            # them use the forecast wind on arrival and the mean of both winds halfway.
            return self.carried(2*now-self.decode(forecast,calendar[:,2]),now)
        return x,dx,guess,self.carried(old,now),follow,outlook

    def passes(self,old,now,calendar,ahead=None):
        """The passes of the local first guess for two physical states, for its fit."""
        x=self.encode(now,calendar[:,1])
        dx=x-self.encode(old,calendar[:,0])
        outlook=self.outlook(now,calendar,ahead)
        return self.local.passes(*self._local_inputs(old,now,calendar,x,dx,self.broad_guess(x,dx)[0],outlook))

    def first_guess(self,old,now,calendar,ahead=None):
        """First guess of the next encoded state from two physical states."""
        x=self.encode(now,calendar[:,1])
        return self._guess(old,now,calendar,x,x-self.encode(old,calendar[:,0]),self.outlook(now,calendar,ahead))[0]

    @full_products()
    def _guess(self,old,now,calendar,x,dx,outlook=None):
        """The first guess, what it adds to damped persistence, and the profiles carried by its wind."""
        first,change=self.broad_guess(x,dx)
        if self.local is None:
            return first,change,None
        better,carried=self.local(*self._local_inputs(old,now,calendar,x,dx,first,outlook))
        if self.cells is not None:
            better=better+self.cells(x,dx,better,calendar[:,1],outlook)
        return better,change+(better-first),carried

    def shared_guess(self,old,now,calendar,ahead=None):
        """The first guess without the cell corrections, and the inputs of these, for their fit."""
        x=self.encode(now,calendar[:,1])
        dx=x-self.encode(old,calendar[:,0])
        outlook=self.outlook(now,calendar,ahead)
        first=self.local(*self._local_inputs(old,now,calendar,x,dx,self.broad_guess(x,dx)[0],outlook))[0]
        return first,(x,dx,first,calendar[:,1],outlook)

    def broad_guess(self,x,dx):
        """The first guess without its local correction, and the part of it that the propagator adds.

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

    def _stage(self,part,i,h,lead,season,noise,signals):
        globe=(self.block_pool,self.block_distance) if self.arch['links'] else None
        # The members of an ensemble differ by their noise alone, so none of them loses units by chance.
        drop=self.drop if self.training and noise is None else 0.
        args=(h,self.pool,self.regions,lead,season,self.tilt if self.seasonal else None,noise,globe,signals,drop)
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(part.stages[i],*args,use_reentrant=False)
        return part.stages[i](*args)

    def forward(self,old,now,calendar,lead,noise=None,guide=None,known=None,ahead=None,inside=None):
        """Return the encoded sample [B,83,H,W], the expert balance loss and the concepts.

        noise is [B,K,H,W] from aerofno.v3.noise.Stream. Without it the
        transition is deterministic, which is only meant for inspection.
        The concepts [B,12,n] are those that the network states itself, or
        None without a concept layer. Where the boolean known [B,12,n] is
        true, the later stages are told guide [B,12,n] instead. ahead is
        the forecast of the dynamical core from the state now, if it is known.
        inside [B,H,W,N] is what an analysis on finer cells holds beyond the
        estimate of the fine part (see `inside`), for a network whose
        Generator reads it: give it with the `ahead` that started from that
        analysis. Where the core starts here instead, the Generator reads
        what the flow drew for the member, or zeros if nothing was drawn.
        """
        if (old.shape!=now.shape or now.ndim!=4 or now.shape[1:]!=(C,*self.shape)
                or calendar.shape!=(len(now),3,8)):
            raise ValueError('Expected two [B,83,H,W] states and [B,3,8] calendar')
        if noise is not None:
            if noise.shape!=(len(now),self.field.count+self.grain+self.chance,*self.shape):
                raise ValueError('Expected one [K,H,W] noise stack per state, with the grain of the cells and the '
                                 'chance of the flow after the fields')
            noise=noise.permute(0,2,3,1)
        if (guide is None)!=(known is None) or (guide is not None and not self.named):
            raise ValueError('guide and known go together and need a concept layer')
        if guide is not None and not (guide.shape==known.shape==(len(now),12,len(self.named))
                                      and known.dtype==torch.bool):
            raise ValueError('Expected guide and boolean known of shape [B,12,concepts]')
        first,added,loss,stated=self._run(old,now,calendar,lead,noise,guide,known,ahead,inside)
        blend=added[0] if len(added)==1 else sum(part*delta for part,delta in zip(self.share,added))
        return first+self.prior*blend,loss,stated

    def separate(self,old,now,calendar,lead,noise=None,ahead=None,inside=None):
        """The forecast of every network by itself [networks,B,83,H,W]."""
        if noise is not None:
            noise=noise.permute(0,2,3,1)
        first,added,_,_=self._run(old,now,calendar,lead,noise,None,None,ahead,inside)
        return first+self.prior*torch.stack(added)

    def _run(self,old,now,calendar,lead,noise,guide,known,ahead,inside=None):
        """The first guess, what every network adds to it in units of `prior`, the balance loss and the concepts."""
        if inside is not None and (not self.fine or ahead is None or inside.shape!=(len(now),*self.shape,NUMBERS)):
            raise ValueError('inside [B,H,W,N] goes with ahead and is read by a Generator with fine')
        if self.fine and ahead is not None and inside is None:
            raise ValueError('A Generator with fine must be told the inside of the cells from which ahead started '
                             '(SphereForecast.stored_inside)')
        current=transform(now)
        x=(current-self.climate(calendar[:,1]))/self.scale
        dx=x-self.encode(old,calendar[:,0])
        meta=torch.cat((self.static.expand(len(now),-1,-1,-1),
                        calendar[:,2,:,None,None].expand(-1,-1,*self.shape)),1)
        z=torch.cat((x.clamp(-6,6),dx.clamp(-5,5),meta),1)
        half=partial(torch.autocast,now.device.type,dtype=torch.bfloat16)
        networks=(self,*self.twins)
        added=[]
        grain=chance=None
        if noise is not None and (self.grain or self.chance):
            noise,grain,chance=noise.split((self.field.count,self.grain,self.chance),-1)
            grain,chance=(grain if self.grain else None),(chance if self.chance else None)
        with half(enabled=self.half):
            lifted=[part.lift(z.permute(0,2,3,1),lead).float() for part in networks]
            with half(enabled=False):
                outlook=None
                if self.core is not None:
                    with torch.no_grad():
                        if ahead is None:
                            # The core starts here, from a fine part that may be a draw of this member.
                            ahead,inside=self.started(now,calendar[:,1],chance)
                        outlook=self.encoded_outlook(ahead,calendar)
                fine=None
                if self.fine:
                    fine=(now.new_zeros(len(now),*self.shape,NUMBERS) if inside is None
                          else inside.to(now.dtype).clamp(-6,6))
                first,change,delta=self._guess(old,now,calendar,x,dx,outlook)
                expected=signs=None
                if self.signs is not None or self.eddies is not None:
                    with torch.no_grad():
                        expected=self.decode(first,calendar[:,2])
                        if self.signs is not None:
                            signs=torch.cat((self.signs(now),self.signs(expected)),1).permute(0,2,3,1)
            # Annual and semiannual phase of the valid time, for the routers or the modulation only.
            season=calendar[:,2,1:5] if self.seasonal else None
            balance=0.
            for part,h in zip(networks,lifted):
                if change is not None:
                    h=h+part.hint((change/self.prior).clamp(-5,5).permute(0,2,3,1),lead)
                if outlook is not None:
                    gap=((outlook-first).detach()/self.prior).clamp(-5,5)
                    h=h+part.advice(gap.permute(0,2,3,1),lead)
                if noise is not None:
                    h=h+part.stir(noise,lead)
                signals=part.generator(h,lead,signs,grain,fine) if self.generator is not None else None
                h,loss_a=self._stage(part,0,h,lead,season,noise,signals)
                with half(enabled=False):
                    waves=part.sphere(h[...,:self.harm].permute(0,3,1,2)).permute(0,2,3,1)
                h=h+part.longwave(waves,lead)+.7*part.mix(self._stencil(part.spatial,h),lead)
                entry,stated=h,None
                # One pass must stay the same sequence of operations as before the loop existed:
                # their order fixes the last bits of every earlier run.
                for turn in range(self.loops):
                    if turn:
                        h=.5*(part.entry_norm(entry)+part.loop_norm(h))
                    h,loss=self._stage(part,1,h,lead,season,noise,signals)
                    loss_b=loss_b+loss if turn else loss
                    if self.named and turn==self.loops-1:
                        # The first guess already implies a value of every concept. The latent adds to it.
                        base=self.regional(first)
                        stated=base+self.concept_scale*self.concept(self.pool@self.survey(h).flatten(1,2),lead)
                        given=stated if guide is None else torch.where(known,guide.to(stated),stated)
                        told=((given-base)/self.concept_scale).clamp(-6,6)
                        h=h+(self.regions.flatten(0,1)@self.inform(told,lead)).view_as(h)
                    if not turn:
                        if delta is None:
                            src=self.trace(now,old).flatten(1,2)
                            advected=transform(torch.cat((now[:,:5],src),1))[:,5:]
                            delta=(advected-current[:,5:])/self.scale[5:]
                        moved=.32*part.paths(delta.clamp(-3,3).permute(0,2,3,1),lead)
                    h=h+moved
                    if self.eddies is not None:
                        h=h+part.eddies(h,now,expected,calendar[:,1],lead)
                    h,loss=self._stage(part,2,h,lead,season,noise,signals)
                    loss_c=loss_c+loss if turn else loss
                if self.loops>1:
                    loss_b,loss_c=loss_b/self.loops,loss_c/self.loops
                h=h+.6*self._stencil(part.spatial2,F.silu(h))
                h,loss_d=self._stage(part,3,h,lead,season,noise,signals)
                norm,expand,activation,readout=part.final
                hidden=expand(norm(h),lead)
                if noise is not None:
                    hidden=hidden+part.spark(noise,lead)
                hidden=activation(hidden)
                with half(enabled=False):
                    out=readout(hidden.float(),lead).permute(0,3,1,2)
                    if grain is not None and self.rest is not None:
                        out=out+part.rest(h.float(),grain.float(),signs)
                    if self.extra is not None:
                        seen=[norm(h).float(),z.permute(0,2,3,1)]
                        if signs is not None:
                            seen+=[signs,signs.abs()]
                        out=out+part.extra(torch.cat(seen,-1))
                    added.append(out)
                balance=balance+(loss_a+loss_b+loss_c+loss_d)*.25/len(networks)
        return first,added,balance,stated
