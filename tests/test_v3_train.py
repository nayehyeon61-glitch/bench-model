"""The trainer: interrupted runs, averaged weights, dropout, reading ahead, and a pretended GPU."""
import argparse
import json

import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint, train
from aerofno.v3.data import Archive, C, LEVELS, Window, channels, read_ahead
from aerofno.v3.pretend import pretended_gpu


@pytest.fixture
def setting(tiny, tmp_path):
    """A trainer call on 60 random frames of a grid with poles, for a dense network with tiles and dropout."""
    _, _, cfg = tiny
    h, w, n = 5, 8, 60
    rng = np.random.default_rng(0)
    base = np.zeros(C, dtype=np.float32)
    base[0], base[1], base[4], base[5:18], base[18:31], base[57:70] = 280, 1e5, .004, 250, .004, 5e4
    spread = np.maximum(.01 * np.abs(base), 1e-9)
    spread[[2, 3, *range(31, 57)]] = 1.
    state = base[:, None, None] + spread[:, None, None] * rng.normal(size=(n, C, h, w)).astype(np.float32).clip(-3, 3)
    lat, lon = np.linspace(-90, 90, h), np.arange(w) * 360 / w
    names, units = channels()
    root = tmp_path / 'poles'
    root.mkdir()
    np.save(root / 'state.npy', state.astype(np.float32))
    np.savez(root / 'coords.npz', time=np.datetime64('2018-01-01T00', 'h') + 12 * np.arange(n), names=names, units=units,
             levels=LEVELS, lat=lat, lon=lon)
    regions = np.zeros((h, w, 12), dtype=np.float32)
    regions[..., 7] = 1
    np.savez(tmp_path / 'grid.npz', lat=lat, lon=lon, static=np.zeros((6, h, w), dtype=np.float32), regions=regions)
    cfg['architecture'].update(trunk='dense', precision='bf16', local_kernel=3,
                               mesh=dict(cells=2, channels=2, heads=2, blocks=1))
    cfg['period'] = dict(start='2018-01-01T00', validation='2018-01-21T00', stop='2018-01-31T00')
    cfg['training'].update(
        batch=1, optimizer='muon', dropout=.2, average=.9, monitor_cases=2, validation_cases=2, check_every=2,
        extend_knots=True, normalization_frames=16, climatology='constant',
        curriculum=[dict(steps=1, updates=3, batch=3, members=1, peak=1., checkpoint=False),
                    dict(steps=1, updates=3, batch=2, peak=.5), dict(steps=2, updates=3, peak=.5)])
    config = tmp_path / 'config.json'

    def call(out, **changes):
        config.write_text(json.dumps(cfg))
        args = dict(data=root, config=config, grid=tmp_path / 'grid.npz', atlas=None, base=None, relief=None, fine=None,
                    focus=None, fit_only=False, mode='joint', device='cpu', tf32=False, readers=2, resume=False,
                    save_every=2, rehearse=None, network=1)
        return train.run(argparse.Namespace(**{**args, **changes}, out=tmp_path / out))
    return call, cfg, root


def weights(path):
    return checkpoint.load(path)[0].state_dict()


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def history(path):
    records = [json.loads(line) for line in (path / 'history.jsonl').read_text().splitlines()]
    return [{k: v for k, v in r.items() if k != 'seconds'} for r in records]


def interrupted(call, monkeypatch, stopped, *args, **options):
    """A trainer call with resume that dies in the update after `stopped` ones."""
    update, count = train.update, []

    def dying(*given, **more):
        count.append(1)
        if len(count) > stopped:
            raise KeyboardInterrupt
        return update(*given, **more)
    with monkeypatch.context() as patch:
        patch.setattr(train, 'update', dying)
        with pytest.raises(KeyboardInterrupt):
            call(*args, **options, resume=True)


@pytest.mark.parametrize('stopped, every', ((2, 2), (5, 2), (8, 2), (2, 5)))
def test_an_interrupted_run_ends_where_an_undisturbed_one_does(setting, tmp_path, monkeypatch, stopped, every):
    call, cfg, _ = setting
    call('whole')
    records = history(tmp_path / 'whole')
    assert [r['update'] for r in records] == [2, 3, 5, 6, 8, 9]
    assert all('heldout_crps' in r for r in records) and [('validation_crps' in r) for r in records] == [False] * 4 + [True] * 2
    interrupted(call, monkeypatch, stopped, 'parts', save_every=every)
    assert not (tmp_path / 'parts/model.pt').exists()
    # In the last case it dies before it has stored a state, but after a line of its history.
    assert (tmp_path / 'parts/state.pt').exists() == (every == 2) and history(tmp_path / 'parts')
    # The first guess is not fitted again.
    monkeypatch.setattr(train, '_initialize', None)
    call('parts', resume=True)
    assert history(tmp_path / 'parts') == records
    for name in ('model.pt', 'latest.pt', 'selected.pt'):
        assert same(weights(tmp_path / 'whole' / name), weights(tmp_path / 'parts' / name))
    # A finished run has nothing left to do.
    call('parts', resume=True)
    assert history(tmp_path / 'parts') == records
    cfg['training']['lr'] *= 2
    with pytest.raises(ValueError, match='other settings'):
        call('parts', resume=True)


def test_a_run_never_overwrites_another_one(setting, tmp_path):
    call, cfg, _ = setting
    cfg['training']['curriculum'] = [dict(steps=1, updates=1)]
    call('run')
    with pytest.raises(FileExistsError):
        call('run')
    assert not (tmp_path / 'run/state.pt').exists() and not (tmp_path / 'run/start.pt').exists()


def test_further_networks_share_only_the_training_without_noise(setting, tmp_path, monkeypatch):
    call, cfg, _ = setting
    call('first')
    base = tmp_path / 'first/pretrained.pt'
    assert torch.load(base, weights_only=True)['selection']['update'] == 3
    later = dict(grid=None, base=base)
    interrupted(call, monkeypatch, 4, 'second', network=2, **later)
    call('second', network=2, resume=True, **later)
    call('third', network=3, **later)
    seeds = [checkpoint.load(tmp_path / name / 'model.pt')[1]['training']['seed'] for name in ('first', 'second', 'third')]
    assert len(set(seeds)) == 3 and seeds[0] == cfg['training']['seed']
    for name in ('second', 'third'):
        assert [(r['update'], r['horizon_steps']) for r in history(tmp_path / name)] == [(2, 1), (3, 1), (5, 2), (6, 2)]
        assert not (tmp_path / name / 'pretrained.pt').exists()
    nets = [checkpoint.load(tmp_path / name / 'model.pt')[0] for name in ('first', 'second', 'third')]
    learned = {name for name, _ in nets[0].named_parameters()}
    first, *others = (net.state_dict() for net in nets)
    for other in others:
        # The same first guess, and other weights wherever the noise reaches.
        assert all(torch.equal(v, other[k]) for k, v in first.items() if k not in learned)
        assert not torch.equal(first['stir.weight'], other['stir.weight'])
    assert not torch.equal(others[0]['stir.weight'], others[1]['stir.weight'])
    with pytest.raises(ValueError, match='pretrained.pt'):
        call('fourth', network=4)
    cfg['training']['curriculum'] = cfg['training']['curriculum'][1:]
    with pytest.raises(ValueError, match='starts without noise'):
        call('fourth', network=4, **later)


def test_a_rehearsal_times_every_stage_and_writes_nothing(setting, tmp_path, capsys):
    call, cfg, _ = setting
    rows = call('never', rehearse=2)
    assert [(r['steps'], r['batch'], r['members'], r['updates']) for r in rows] == [(1, 3, 1, 3), (1, 2, 2, 3), (2, 1, 2, 3)]
    assert all(r['seconds_per_update'] > 0 for r in rows)
    told = capsys.readouterr().out
    assert not (tmp_path / 'never').exists() and 'All updates' in told and 'every further network' in told


def test_a_pretended_gpu_trains_the_same_network(setting, tmp_path, monkeypatch):
    call, _, _ = setting
    call('host')
    with pretended_gpu():
        interrupted(call, monkeypatch, 5, 'gpu', device='cuda:0')
        call('gpu', device='cuda:0', resume=True)
    a, b = (weights(tmp_path / k / 'model.pt') for k in ('host', 'gpu'))
    assert a.keys() == b.keys()
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=1e-4, atol=1e-6)
    for x, y in zip(history(tmp_path / 'host'), history(tmp_path / 'gpu'), strict=True):
        assert y.pop('gpu_peak_gb') == 0  # Without a meter nothing is counted.
        assert x['batch']['crps'] == pytest.approx(y['batch']['crps'], rel=1e-5)


def test_the_average_of_the_weights_is_used_only_inside_its_context():
    p = torch.nn.Parameter(torch.zeros(3))
    average = train.Average([p], .5)
    expected = torch.zeros(3)
    for k in range(1, 9):
        with torch.no_grad():
            p.add_(1.)
        average.update()
        expected = torch.lerp(expected, p.detach(), 1 - min(.5, (1 + k) / (10 + k)))
    with average.used():
        torch.testing.assert_close(p.detach(), expected)
    assert (p == 8).all()
    torch.testing.assert_close(average.mean[0], expected)
    off = train.Average([p], 0)
    off.update()
    with off.used():
        assert (p == 8).all()


def test_dropout_acts_only_on_training_without_noise(setting, tmp_path):
    call, cfg, root = setting
    cfg['training']['curriculum'] = [dict(steps=1, updates=1)]
    call('run')
    net, data = checkpoint.load(tmp_path / 'run/model.pt')[0], Archive(root)
    with torch.no_grad():
        for stage in net.stages:
            stage.mesh.back.weight.fill_(.1)
    frames, phases, _ = data.batch([3], 1)
    noise = net.field(net.field.white(1, torch.Generator().manual_seed(0)))

    def forecast(noise=None):
        return net(frames[:, 0], frames[:, 1], phases, 1, noise)[0]
    net.use_checkpoint, net.drop = False, .5
    assert torch.equal(forecast(), forecast()) and torch.equal(forecast(noise), forecast(noise))
    net.train()
    assert torch.equal(forecast(noise), forecast(noise)) and not torch.equal(forecast(), forecast())
    net.drop = 0.
    assert torch.equal(forecast(), forecast())


def test_windows_are_read_in_order_and_hold_what_the_archive_has(setting):
    _, _, root = setting
    data = Archive(root)
    window = Window(data, [4, 9], 2)
    frames, _, _ = data.batch([4, 9], 2)
    assert torch.equal(window.pair, frames[:, :2]) and window.outlook is None
    assert torch.equal(torch.stack([y for y, _ in window.targets], 1), frames[:, 2:])
    for readers in (0, 1, 3):
        assert list(read_ahead((lambda k=k: k * k for k in range(7)), readers)) == [k * k for k in range(7)]

    def broken():
        raise OSError('disk')
    with pytest.raises(OSError):
        list(read_ahead([lambda: 1, broken, lambda: 2], 2))


def test_new_settings_are_checked(setting):
    _, cfg, _ = setting
    train.validate_config(cfg)
    t, a = cfg['training'], cfg['architecture']
    stage = t['curriculum'][-1]
    for bad in (dict(dropout=1.), dict(dropout=-.1), dict(average=1.), dict(monitor_cases=-1), dict(monitor_cases=1.5),
                dict(curriculum=[dict(stage, batch=0)]), dict(curriculum=[dict(stage, checkpoint=1)])):
        with pytest.raises(ValueError):
            train.validate_config(dict(cfg, training=dict(t, **bad)))
    for bad in (dict(cells=2), dict(cells=2, channels=2, heads=3, blocks=1), dict(cells=2, channels=2, heads=2, blocks=0)):
        with pytest.raises(ValueError, match='mesh'):
            train.validate_config(dict(cfg, architecture=dict(a, mesh=bad)))
