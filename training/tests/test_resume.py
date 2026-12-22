"""Stop-then-resume equals an uninterrupted run (CPU, 2 ranks, gloo, 3 tiny epochs)."""

import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file

from model.recipe import learning_rate, load_recipe
from tests.synthetic import make_root
from train import validation_generator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_SCRIPT = os.path.join(ROOT, 'train.py')
# (recipe, crop = val size): the full 4.25 graph on 64 px crops, E1 with the 4.25.lite pyramid (largest scale 32) on 128 px crops
CASES = [
    ('recipe_v4.25.toml', 64),
    ('recipe_v4.25.lite.luma_input.depth4_dil1232.toml', 128),
]


def test_extra_validation_keeps_training_rng():
    from torch.utils.data import DataLoader

    def training_draws(every_epoch):
        torch.manual_seed(1234)
        draws = []
        val_data = DataLoader([1])
        for epoch in range(1, 12):
            draws.append(torch.randint(0, 2**31, (2,)))
            if every_epoch or epoch % 5 == 0 or epoch == 11:
                val_data.generator = (
                    validation_generator(1234, epoch, 5, epoch == 11) if every_epoch else None
                )
                assert list(val_data) == [1]
        return [torch.stack(draws), torch.get_rng_state()]

    with torch.random.fork_rng(devices=[]):
        for sparse, dense in zip(training_draws(False), training_draws(True), strict=True):
            assert torch.equal(sparse, dense)


def train_args(recipe, size):
    return [
        '--trainer', 'standard',
        '--epoch', '3',
        '--batch_size', '2',
        '--num_workers', '0',
        '--val_size', str(size), str(size),
        '--val_batch_size', '2',
        '--log_interval', '1',
        '--warmup_steps', '2',
        '--lr_peak', '1e-4',
        '--datasets', 'vimeo_triplet,seven',
        '--recipe', os.path.join(ROOT, 'configs', recipe),
    ]  # fmt: skip


def command(train_root, policies, log_dir, recipe, size):
    env = os.environ | {
        'ACCELERATE_USE_CPU': 'true',
        'OMP_NUM_THREADS': '2',
        'PYTHONUNBUFFERED': '1',
        'RIFE_TRAIN_ROOT': train_root,
        'RIFE_REVIEW_FIXTURE': '',
        'RIFE_REVIEW_PUBLISH_COMMAND': '',
    }
    cmd = [
        sys.executable,
        '-m',
        'torch.distributed.run',
        '--standalone',
        '--nproc_per_node=2',
        TRAIN_SCRIPT,
        '--log_dir',
        log_dir,
        '--dataset_policies',
        policies,
        *train_args(recipe, size),
    ]
    return cmd, env


def rows(path):
    """Rows by step, last write wins (a killed run may have logged past its last checkpoint)."""
    drop = {'wall_time', 'eval_time_s', 's_per_step', 'data_wait_s_per_step', 'max_mem_gb'}
    out = {}
    with open(path) as f:
        lines = f.read().splitlines()
    for line in lines:
        row = {k: v for k, v in json.loads(line).items() if k not in drop}
        out[row['step']] = row
    return out


@pytest.mark.parametrize(('recipe', 'size'), CASES)
def test_kill_then_resume_equals_uninterrupted(tmp_path, recipe, size):
    train_root = str(tmp_path / 'data')
    policies = make_root(train_root, crop=size)
    full, part = str(tmp_path / 'full'), str(tmp_path / 'part')
    cmd, env = command(train_root, policies, full, recipe, size)
    subprocess.run(cmd, check=True, env=env, cwd=ROOT, stdout=subprocess.DEVNULL)

    cmd, env = command(train_root, policies, part, recipe, size)
    latest = os.path.join(part, 'checkpoints', 'latest')
    # Kill the publishing rank at the epoch boundary. Torchrun owns both rank
    # processes and shuts down the surviving rank before reporting the failure.
    crash_after_publish = """
import os
import runpy
import signal
import sys

_, latest, *sys.argv = sys.argv
replace = os.replace

def replace_then_kill(src, dst, *args, **kwargs):
    replace(src, dst, *args, **kwargs)
    if os.fspath(dst) == latest:
        os.kill(os.getpid(), signal.SIGKILL)

os.replace = replace_then_kill
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    script_index = cmd.index(TRAIN_SCRIPT)
    launcher, train = cmd[:script_index], cmd[script_index:]
    crashed = subprocess.run(
        [*launcher, '--no-python', sys.executable, '-c', crash_after_publish, latest, *train],
        check=False,
        env=env,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=600,
    )
    assert crashed.returncode and 'SIGKILL' in crashed.stderr, crashed.stderr
    assert os.path.isfile(latest)
    assert not os.path.exists(os.path.join(part, 'flownet.pkl.tmp'))

    subprocess.run(cmd, check=True, env=env, cwd=ROOT, stdout=subprocess.DEVNULL)
    assert rows(os.path.join(part, 'eval.jsonl')) == rows(os.path.join(full, 'eval.jsonl'))
    assert rows(os.path.join(part, 'train.jsonl')) == rows(os.path.join(full, 'train.jsonl'))
    a = torch.load(os.path.join(full, 'flownet.pkl'), weights_only=True)
    b = torch.load(os.path.join(part, 'flownet.pkl'), weights_only=True)
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_steps_option_fixes_total_steps(tmp_path):
    """--steps N stops after exactly N optimizer steps (last epoch partial) and evaluates there."""
    recipe, size = CASES[0]
    train_root = str(tmp_path / 'data')
    policies = make_root(train_root, crop=size)
    log_dir = str(tmp_path / 'run')
    cmd, env = command(train_root, policies, log_dir, recipe, size)
    from PIL import Image

    fixture = tmp_path / 'fixture'
    folder = fixture / 'frames' / 'val'
    folder.mkdir(parents=True)
    for i in range(3):
        with Image.open(tmp_path / 'data' / 'vimeo_triplet' / 's011' / f'{i:05}.png') as src:
            src.crop((0, 0, size, size)).save(folder / f'{i}-gt.webp', lossless=True)
    (fixture / 'manifest.json').write_text(
        json.dumps(
            {
                'width': size,
                'height': size,
                'clips': [
                    {
                        'id': 'val',
                        'first': 0,
                        'pairs': 1,
                        'crop': [0, 0],
                        'source_size': list(src.size),
                    }
                ],
            }
        )
    )
    env['RIFE_REVIEW_FIXTURE'] = str(fixture)
    env['RIFE_EMA_HISTORY_ROOT'] = str(tmp_path / 'archive')
    steps = 5
    subprocess.run(
        [*cmd, '--steps', str(steps)], check=True, env=env, cwd=ROOT, stdout=subprocess.DEVNULL
    )
    train = rows(os.path.join(log_dir, 'train.jsonl'))
    evals = rows(os.path.join(log_dir, 'eval.jsonl'))
    assert max(train) == steps
    last = train[steps]['epoch']
    assert last >= 1, 'synthetic epoch too long for a partial last epoch'
    assert max(e['epoch'] for e in evals.values()) == last + 1
    exports = sorted((tmp_path / 'archive' / 'run').glob('*.pkl'))
    assert len(exports) == last + 1
    assert exports[-1].name == f'epoch_{last + 1:04d}_step_{steps:08d}.pkl'
    assert exports[-1].read_bytes() == (tmp_path / 'run' / 'flownet.pkl').read_bytes()
    history = tmp_path / 'run' / 'review'
    assert sorted(p.name for p in history.glob('epoch-*')) == ['epoch-0', f'epoch-{last + 1}']
    saved = json.loads((history / f'epoch-{last + 1}' / 'manifest.json').read_text())
    assert saved['step'] == steps and saved['blocks'] == [2, 3, 4]
    recipe_dict = load_recipe(os.path.join(ROOT, 'configs', recipe))
    assert train[steps]['lr'] == learning_rate(recipe_dict, steps - 1, steps, 1e-4, 2)


@pytest.mark.parametrize('weighted', [False, True])
def test_pause_mid_epoch_preserves_prefetched_batches_and_ema(tmp_path, weighted):
    """Two ranks, two workers per rank, pause before the first logging boundary; `weighted`: with --sample_weights."""
    recipe, size = CASES[0]
    train_root = str(tmp_path / 'data')
    policies = make_root(train_root, crop=size)
    full, part = tmp_path / 'full', tmp_path / 'part'
    weights = tmp_path / 'weights.jsonl'
    weight = {'s000': 0, 's001': 3}
    lines = [
        json.dumps({'dataset': name, 'seq': f's{i:03d}', 'weight': weight.get(f's{i:03d}', 1)})
        for name, n in (('vimeo_triplet', 12), ('seven', 6))
        for i in range(n)
    ]
    weights.write_text('\n'.join(lines))

    def run(folder, check=True):
        cmd, env = command(train_root, policies, str(folder), recipe, size)
        cmd.extend(
            ['--num_workers', '2', '--log_interval', '2', '--epoch', '2', '--keep_all_checkpoints']
        )
        if weighted:
            cmd.extend(['--sample_weights', str(weights)])
        return subprocess.run(cmd, env=env, cwd=ROOT, check=check, capture_output=True, text=True)

    part.mkdir()
    pause = part / 'PAUSE'
    pause.touch()
    run(part)
    assert not pause.exists()
    ckpt = part / 'checkpoints'
    assert (ckpt / 'latest').read_text().strip() == 'step_00000001'
    assert sorted(rows(part / 'eval.jsonl')) == [0]
    assert not (part / 'train.jsonl').exists()
    assert len(list((ckpt / 'step_00000001').glob('progress_*.pt'))) == 2
    run(part)
    run(full)
    assert rows(part / 'train.jsonl') == rows(full / 'train.jsonl')
    assert rows(part / 'eval.jsonl') == rows(full / 'eval.jsonl')
    last = (ckpt / 'latest').read_text().strip()
    assert last == (full / 'checkpoints/latest').read_text().strip()
    students = [load_file(d / 'checkpoints' / last / 'model.safetensors') for d in (part, full)]
    torch.testing.assert_close(*students, rtol=0, atol=0)
    for filename in ('custom_checkpoint_0.pkl', 'custom_checkpoint_1.pkl', 'optimizer.bin'):
        saved = [
            torch.load(d / 'checkpoints' / last / filename, weights_only=True) for d in (part, full)
        ]
        torch.testing.assert_close(*saved, rtol=0, atol=0)
    if weighted:
        weights.write_text('\n'.join(lines).replace('3}', '2}'))
        refused = run(part, check=False)
        assert refused.returncode != 0 and 'sample_weights' in refused.stderr
