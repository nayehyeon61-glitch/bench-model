"""Muon for the weight matrices of the trunk, AdamW for every other parameter.

Muon (Jordan et al., 2024) replaces the momentum of a weight matrix by an
approximation of its nearest semi-orthogonal matrix, so that every direction
of the matrix learns at a similar rate. The small low-rank factors, biases,
gains, regional tokens, spectral multipliers and routers stay with AdamW.
"""
import torch

# Coefficients of the quintic Newton-Schulz iteration published with Muon.
QUINTIC = (3.4445, -4.7750, 2.0315)
SMALLEST = 16


def orthogonalize(x, iterations=5):
    """Semi-orthogonal matrix near x [..., m, n]: singular values end up around one."""
    tall = x.shape[-2] > x.shape[-1]
    x = x.mT if tall else x
    x = x / torch.linalg.matrix_norm(x, keepdim=True).clamp_min(1e-12)
    a, b, c = QUINTIC
    for _ in range(iterations):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.mT if tall else x


def as_matrices(p):
    """A parameter as a batch of matrices: convolution kernels are flattened per output."""
    return p.flatten(1) if p.ndim == 4 else p


def is_matrix(name, p):
    """Whether Muon trains this parameter: a weight with at least 16 rows and columns."""
    if not name.endswith('weight') or p.ndim not in (2, 3, 4):
        return False
    return min(as_matrices(p).shape[-2:]) >= SMALLEST


class Muon(torch.optim.Optimizer):
    """One optimizer with two kinds of parameter groups, told apart by `matrix`.

    With half=True the products of the iteration run in bf16, as in the
    published code. The weights and all states stay in float32.
    """

    def __init__(self, groups, momentum=.95, betas=(.9, .999), eps=1e-8, half=False):
        super().__init__(groups, dict(matrix=False, weight_decay=0., momentum=momentum, betas=betas, eps=eps))
        self.half = half

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError('Closures are not supported')
        for group in self.param_groups:
            lr = group['lr']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                p.mul_(1 - lr * group['weight_decay'])
                if group['matrix']:
                    if not state:
                        state['momentum'] = torch.zeros_like(p)
                    m = state['momentum'].mul_(group['momentum']).add_(p.grad)
                    # Nesterov: look ahead by one more step of the momentum.
                    g = as_matrices(p.grad + group['momentum'] * m)
                    rows, columns = g.shape[-2:]
                    with torch.autocast(g.device.type, torch.bfloat16, enabled=self.half):
                        g = orthogonalize(g)
                    p.add_(g.reshape_as(p), alpha=-lr * max(1., rows / columns) ** .5)
                    continue
                if not state:
                    state.update(count=0, mean=torch.zeros_like(p), square=torch.zeros_like(p))
                state['count'] += 1
                first, second = group['betas']
                state['mean'].lerp_(p.grad, 1 - first)
                state['square'].mul_(second).addcmul_(p.grad, p.grad, value=1 - second)
                scale = (state['square'] / (1 - second ** state['count'])).sqrt_().add_(group['eps'])
                p.addcdiv_(state['mean'], scale, value=-lr / (1 - first ** state['count']))


def build(net, params, t):
    """The optimizer named by training.optimizer for the trainable parameters."""
    if t['optimizer'] == 'adamw':
        return torch.optim.AdamW(params, lr=t['lr'], weight_decay=t['weight_decay'])
    if t['optimizer'] != 'muon':
        raise ValueError("training.optimizer must be 'adamw' or 'muon'")
    trained = {id(p) for p in params}
    matrices, others = [], []
    for name, p in net.named_parameters():
        if id(p) in trained:
            (matrices if is_matrix(name, p) else others).append(p)
    groups = [dict(params=others, lr=t['lr'], weight_decay=t['weight_decay']),
              dict(params=matrices, lr=t['muon_lr'], weight_decay=t['weight_decay'], matrix=True)]
    return Muon([g for g in groups if g['params']], half=net.half)
