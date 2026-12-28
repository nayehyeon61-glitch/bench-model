"""Prune a trained model and refit what is left to the dense model.

After Shin, Park, Lee and Lee (2024), "Rethinking pruning large language
models: benefits and pitfalls of reconstruction error minimization". The
weights of the layers inside the four stages are cut to one sparsity, by
magnitude or by Wanda (Sun et al., 2024). Each stage is then refitted so that
it returns what the dense stage returns (block-wise reconstruction), on
inputs that the dense model propagates (global propagation) or that the
stages refitted before it propagate. The calibration states are analyses of
the training period, or states that the dense model generates itself, which
here are the states of its own forecasts. The cross-block variant of the
paper is not implemented.

    python -m aerofno.v3.prune --model runs/v3/model.pt --data data/atlas \\
        --out runs/v3/sparse.pt --sparsity 0.5 --criterion wanda --reconstruct
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import checkpoint
from .data import Archive, DT, clock
from .model import SphereForecast
from .noise import Stream
from .objective import validate
from .temporal import TimeLinear

LEADS = range(1, 31)


def layers(net):
    """The layers that are pruned, by name: every time-conditioned linear layer inside a stage."""
    return {name: module for name, module in net.stages.named_modules() if isinstance(module, TimeLinear)}


def masked_copy(net):
    """A network with the weights of `net` and a mask on every layer that can be pruned."""
    if net.twins:
        raise ValueError('Prune the weights of the networks before they are joined')
    twin = SphereForecast(dict(net.arch, sparse=True), net.latitude.cpu().numpy(), net.longitude.cpu().numpy(),
                          net.static, net.regions, {k: getattr(net, k) for k in checkpoint.STATS}, net.relief)
    keys = twin.load_state_dict(net.state_dict(), strict=False)
    if keys.unexpected_keys or any(not k.endswith('.mask') for k in keys.missing_keys):
        raise ValueError('The two architectures differ in more than the masks')
    return twin.to(net.area.device).eval()


@torch.no_grad()
def calibration(net, archive, starts, batches, batch, steps, generated, seed, per=8):
    """Inputs of single forecast steps: a list of (old, now, calendar, lead, noise), each one batch.

    Starts are drawn in groups of `batch`. Each group gives up to `per` batches
    at distinct random leads up to `steps`. With generated=True a batch holds
    the states of one free member per start, forecast by `net` itself.
    Otherwise it holds the analyses of the same valid times. The noise is
    what a forecast draws at that lead.
    """
    starts = np.asarray(starts)
    if type(batches) is not int or batches < 1 or len(starts) < batch or not 1 <= steps <= 30:
        raise ValueError('Calibration needs a positive number of batches and at least one batch of starts')
    rng = np.random.default_rng(seed)
    device = net.area.device
    generator = torch.Generator(device=device).manual_seed(seed)
    out = []
    while len(out) < batches:
        ids = np.sort(rng.choice(starts, batch, replace=False))
        leads = np.sort(rng.choice(np.arange(1, steps + 1), min(per, steps, batches - len(out)), replace=False))
        times = archive.time[ids, None] + np.arange(-1, steps + 1) * DT
        phases = clock(times.ravel()).reshape(batch, steps + 2, 8).to(device)
        stream = Stream(net, batch, steps, generator)
        old, now = archive.batch(ids, 0)[0].to(device).unbind(1)
        for k in range(1, int(leads[-1]) + 1):
            noise = stream.next()
            calendar = phases[:, k - 1:k + 2]
            if not generated and k > 1:
                old, now = (torch.from_numpy(archive.state[ids + j]).to(device) for j in (k - 2, k - 1))
            if k in leads:
                out.append((old.cpu(), now.cpu(), calendar.cpu(), k, noise.cpu()))
            if generated and k < leads[-1]:
                old, now = now, net.decode(net(old, now, calendar, k, noise)[0], calendar[:, 2])
    return out


def _run(net, sample):
    device = net.area.device
    old, now, calendar, lead, noise = sample
    return net(old.to(device), now.to(device), calendar.to(device), lead, noise.to(device))


def _stage(net, index, received):
    h, lead, season = received
    device = net.area.device
    return net.stages[index](h.to(device), net.pool, net.regions, lead,
                             None if season is None else season.to(device),
                             net.tilt if net.seasonal else None)[0]


@torch.no_grad()
def record(net, index, samples):
    """What stage `index` receives and returns while `net` runs the samples.

    A list of ((latent, lead, season), output), one entry per sample, on the CPU.
    """
    seen = []

    def keep(module, args, result):
        season = None if args[4] is None else args[4].cpu()
        seen.append(((args[0].cpu(), args[3], season), result[0].cpu()))
    hook = net.stages[index].register_forward_hook(keep)
    try:
        for sample in samples:
            _run(net, sample)
    finally:
        hook.remove()
    return seen


@torch.no_grad()
def input_norms(net, samples):
    """Euclidean norm of every input feature of every prunable layer over the tokens of the samples."""
    total = {}

    def add(name):
        def hook(module, args):
            x = args[0].reshape(-1, args[0].shape[-1]).double()
            total[name] = total.get(name, 0) + x.square().sum(0)
        return hook
    hooks = [layer.register_forward_pre_hook(add(name)) for name, layer in layers(net).items()]
    try:
        for sample in samples:
            _run(net, sample)
    finally:
        for hook in hooks:
            hook.remove()
    return {name: value.sqrt().float() for name, value in total.items()}


@torch.no_grad()
def prune(net, sparsity, criterion, norms=None):
    """Set the mask of every prunable layer and zero the removed weights. Returns the share removed.

    `magnitude` removes the smallest weights of each layer. `wanda` removes,
    for each output of a layer, the weights with the smallest product of
    magnitude and input norm. The magnitude is that of the merged weight,
    averaged over the 30 forecast steps.
    """
    if not 0 <= sparsity < 1:
        raise ValueError('sparsity must lie in [0,1)')
    if criterion not in ('magnitude', 'wanda') or (criterion == 'wanda' and norms is None):
        raise ValueError("criterion must be 'magnitude' or 'wanda', and wanda needs input norms")
    removed = total = 0
    for name, layer in layers(net).items():
        if layer.mask is None:
            raise ValueError('This network has no masks. Prune a masked_copy of it')
        score = torch.stack([layer.weight_at(lead) for lead in LEADS]).abs().mean(0)
        if criterion == 'wanda':
            norm = norms.get(name)
            # A layer that saw no token, such as an expert that was never chosen, is cut by magnitude.
            if norm is not None and norm.any():
                score = score * norm.to(score)
            cut = score.argsort(1)[:, :round(sparsity * score.shape[1])]
            keep = torch.ones_like(score, dtype=torch.bool).scatter_(1, cut, False)
        else:
            keep = torch.ones(score.numel(), dtype=torch.bool, device=score.device)
            keep[score.flatten().argsort()[:round(sparsity * score.numel())]] = False
            keep = keep.view_as(score)
        layer.mask.copy_(keep)
        layer.weight.mul_(keep)
        removed += int((~keep).sum())
        total += keep.numel()
    return removed / total


def reconstruct(net, dense, samples, propagate_dense=True, epochs=10, lr=2e-4, seed=0):
    """Refit the stages of `net`, one after the other, to those of `dense`. Returns the last loss per stage.

    A stage minimizes the squared difference between its output and that of
    the dense stage for the same input. With propagate_dense the input is
    what the dense model passes to that stage, otherwise what `net` passes
    after the stages refitted so far. Adam with one batch per step, a learning
    rate that falls linearly to zero, no weight decay and no clipping, as in
    Shin et al. (2024).
    """
    if epochs < 1 or not lr > 0:
        raise ValueError('Reconstruction needs at least one epoch and a positive learning rate')
    rng = np.random.default_rng(seed)
    device = net.area.device
    last = []
    for index in range(len(net.stages)):
        seen = record(dense if propagate_dense else net, index, samples)
        received = [a for a, _ in seen]
        if propagate_dense:
            targets = [out for _, out in seen]
        else:
            with torch.no_grad():
                targets = [_stage(dense, index, a).cpu() for a in received]
        del seen
        params = [p for p in net.stages[index].parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=lr)
        total = epochs * len(received)
        decay = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1 - step / total)
        for _ in range(epochs):
            running = 0.
            for j in rng.permutation(len(received)):
                loss = (_stage(net, index, received[j]) - targets[j].to(device)).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite reconstruction loss in stage {index}')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                decay.step()
                running += float(loss.detach())
        last.append(running / len(received))
    return last


@torch.no_grad()
def errors(net, dense, samples):
    """Per stage: squared difference of what the two networks return, relative to the dense output.

    Both networks run every sample from its start, so the departures of
    earlier stages reach the later ones, as they do in a forecast step.
    """
    kept = {id(model): [] for model in (dense, net)}
    # A looped network calls its middle stages several times, so each output is kept with its stage.
    hooks = [stage.register_forward_hook(lambda module, args, result, to=kept[id(model)], i=i: to.append((i, result[0])))
             for model in (dense, net) for i, stage in enumerate(model.stages)]
    difference = torch.zeros(len(net.stages), dtype=torch.float64)
    power = torch.zeros_like(difference)
    try:
        for sample in samples:
            for model in (dense, net):
                kept[id(model)].clear()
                _run(model, sample)
            for (i, a), (_, b) in zip(kept[id(dense)], kept[id(net)]):
                difference[i] += float((a - b).double().square().mean())
                power[i] += float(a.double().square().mean())
    finally:
        for hook in hooks:
            hook.remove()
    return (difference / power).tolist()


def run(args):
    dense, cfg = checkpoint.load(args.model)
    data = Archive(args.data)
    checkpoint.same_grid(dense, data.lat, data.lon)
    if args.samples % args.batch or args.heldout % args.batch or min(args.samples, args.heldout, args.batch) < 1:
        raise ValueError('--samples and --heldout must be positive multiples of --batch')
    dense.to(args.device)
    period, steps = cfg['period'], cfg['forecast']['steps']
    training = data.starts(period['start'], period['validation'], steps)
    later = data.starts(period['validation'], period['stop'], steps)
    generated = args.calibration == 'generated'
    calibrate = calibration(dense, data, training, args.samples // args.batch, args.batch, steps, generated, args.seed)
    net = masked_copy(dense)
    norms = input_norms(dense, calibrate) if args.criterion == 'wanda' else None
    share = prune(net, args.sparsity, args.criterion, norms)
    prunable = sum(layer.mask.numel() for layer in layers(net).values())
    report = dict(base_sha256=checkpoint.digest(args.model), criterion=args.criterion, sparsity=share,
                  weights=dict(prunable=prunable, removed=round(share * prunable),
                               parameters=sum(p.numel() for p in net.parameters())),
                  reconstruct=bool(args.reconstruct), inputs=args.inputs if args.reconstruct else None,
                  calibration=args.calibration, samples=args.samples, batch=args.batch,
                  epochs=args.epochs, lr=args.lr, seed=args.seed)
    if args.reconstruct:
        report['last_loss'] = reconstruct(net, dense, calibrate, args.inputs == 'dense', args.epochs, args.lr, args.seed)
    # The held-out states are forecast states of the validation period, which is what a forecast feeds the stages.
    held = calibration(dense, data, later, args.heldout // args.batch, args.batch, steps, True, args.seed + 1)
    report['error'] = dict(calibration=errors(net, dense, calibrate), heldout=errors(net, dense, held))
    if args.validate:
        count = min(len(later), cfg['training']['validation_cases'])
        cases = later[np.linspace(0, len(later) - 1, count, dtype=int)]
        report['validation_crps'] = dict(dense=validate(dense, data, cases, steps, cfg)[0],
                                         pruned=validate(net, data, cases, steps, cfg)[0])
    checkpoint.save(args.out, net, dict(cfg, architecture=dict(net.arch)), report)
    args.out.with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True, help='Dense V3 model.pt')
    parser.add_argument('--data', type=Path, required=True, help='Archive directory with the analyses')
    parser.add_argument('--out', type=Path, required=True, help='Pruned model .pt. A .json report is written beside it')
    parser.add_argument('--sparsity', type=float, default=.5, help='Share of the stage weights to remove')
    parser.add_argument('--criterion', choices=['magnitude', 'wanda'], default='wanda')
    parser.add_argument('--reconstruct', action='store_true', help='Refit each stage to the dense stage')
    parser.add_argument('--inputs', choices=['dense', 'pruned'], default='dense',
                        help='Which model propagates the inputs of a stage. dense is global propagation')
    parser.add_argument('--calibration', choices=['generated', 'analyses'], default='generated')
    parser.add_argument('--samples', type=int, default=128, help='Calibration forecast steps')
    parser.add_argument('--heldout', type=int, default=64, help='Forecast steps of the validation period for the error')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--validate', action='store_true', help='Also report the validation CRPS of both models')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
