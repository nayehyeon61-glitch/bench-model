"""Time-varying low-rank updates for 12-hour recurrent transitions."""
from bisect import bisect_left
import math

import torch
from torch import nn
from torch.nn import functional as F


def knots_in_steps(hours):
    if (len(hours)<2 or hours[0]!=12 or hours[-1]!=360 or
            any(type(h) is not int or h%12 for h in hours)
            or any(a>=b for a,b in zip(hours,hours[1:]))):
        raise ValueError("Use increasing 12 h knots covering the closed interval [12,360]")
    return tuple(h//12 for h in hours)


class TimeLinear(nn.Linear):
    """W(s) = W0 + alpha/r * B(s) A. Preserve nn.Linear's original weight keys.

    B(s) interpolates two adjacent forecast-horizon matrices. A is shared
    between horizons of one layer. Lead indices are 1-based, never datetimes.

    masked=True adds a boolean `mask` of the shape of the weight. Where it is
    false, W(s) is zero at every horizon and gets no gradient. That is how a
    pruned layer stays sparse through the low-rank update and further training.
    """
    def __init__(self,inputs,outputs,*,rank,alpha,knot_hours,bias=True,masked=False):
        super().__init__(inputs,outputs,bias=bias)
        if type(rank) is not int or not 1<=rank<=min(inputs,outputs) or not 0<alpha<math.inf:
            raise ValueError("Invalid temporal rank or scale")
        self.knots=knots_in_steps(knot_hours)
        self.factor=float(alpha)/rank
        self.A=nn.Parameter(torch.empty(rank,inputs))
        self.B=nn.Parameter(torch.zeros(len(self.knots),outputs,rank))
        nn.init.normal_(self.A,std=1/math.sqrt(inputs))
        self.register_buffer('mask',torch.ones(outputs,inputs,dtype=torch.bool) if masked else None)

    def right(self,lead):
        if type(lead) is not int or not 1<=lead<=30:
            raise ValueError("lead must be an integer in 1..30")
        j=bisect_left(self.knots,lead)
        if lead==self.knots[j]:
            return self.B[j]
        a,b=self.knots[j-1:j+1]
        return torch.lerp(self.B[j-1],self.B[j],(lead-a)/(b-a))

    @torch.no_grad()
    def extend(self,steps):
        """Give every knot beyond a rollout of `steps` the value of the last knot that it trained.

        Without this a network that was trained on short rollouts meets knots
        at their initial zero when it forecasts further ahead.
        """
        last=bisect_left(self.knots,steps)
        self.B[last+1:]=self.B[last]

    def reach(self):
        """The last knot, in steps, with a value of its own. Untrained ones are zero or repeat the one before."""
        own=[k for k,b,before in zip(self.knots,self.B,[None,*self.B]) if b.any() and (before is None or not torch.equal(b,before))]
        return own[-1] if own else 0

    def _merged(self,lead):
        weight=self.weight+self.factor*(self.right(lead)@self.A)
        return weight if self.mask is None else weight*self.mask

    def forward(self,x,lead):
        # Merge the small update first. One product per token is cheaper than three.
        return F.linear(x,self._merged(lead),self.bias)

    @torch.no_grad()
    def weight_at(self,lead):
        """For export of one fixed lead only. Do not reuse for the whole rollout."""
        return self._merged(lead)


# Branches that an imported Atlas backbone lacks, besides the experts.
ADDED=('stir.','spark.','hint.','advice.','survey.','concept.','inform.','entry_norm.','loop_norm.','generator.','eddies.')
IN_STAGES=('.moe.','.moe_gain','.wide.','.modulation.','.few.','.near.','.links.','.mesh.')


def is_adapter(name):
    """Low-rank matrices and the noise memory, which an adapter file carries."""
    return name.rsplit('.',1)[-1] in ('A','B') or name.startswith('memory.')


def extend(model,steps):
    """Let all layers carry what rollouts of `steps` taught them to the later forecast steps."""
    for layer in model.modules():
        if isinstance(layer,TimeLinear):
            layer.extend(steps)


def longest_rollout(model):
    """How far the rollouts went, in steps, that trained the knots of a model. Zero for a new one."""
    return max((layer.reach() for layer in model.modules() if isinstance(layer,TimeLinear)),default=0)


def configure(model,mode):
    """backbone learns the new MoE before optional low-rank-only adaptation.

    The lora mode also learns the noise memory, so that the spread of an
    adapted model can be recalibrated without touching the base weights.
    transfer learns every branch that an imported Atlas backbone lacks:
    the experts, the two projections of the noise, that of the first guess,
    the concept layer and the normalizations between loops.
    """
    if mode not in {'backbone','joint','lora','transfer'}:
        raise ValueError(mode)
    for name,p in model.named_parameters():
        if name.startswith('twins.'):
            name=name.split('.',2)[2]
        low=is_adapter(name)
        branch=any(part in name for part in IN_STAGES) or name.startswith(ADDED)
        train=(mode=='joint' or (mode=='lora' and low) or
               (mode=='backbone' and not low) or (mode=='transfer' and (low or branch)))
        # The estimate of the fine part and the flow that draws the rest of it belong to the
        # first guess and have fits of their own.
        p.requires_grad_(train and not name.startswith(('detail.','flow.')))
    return [p for p in model.parameters() if p.requires_grad]
