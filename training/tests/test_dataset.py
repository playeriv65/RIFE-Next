import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from dataset import FrameDataset, MixSampler, parse_mix
from tests.synthetic import make_root

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    path = str(tmp_path_factory.mktemp('train_root'))
    return path, make_root(path)


def test_parse_mix():
    assert parse_mix('a:2,b') == {'a': 2.0, 'b': 1.0}
    with pytest.raises(ValueError):
        parse_mix('a,a:2')


def test_train_and_val_samples(root):
    path, policies = root
    mix = parse_mix('vimeo_triplet,seven:0.5')
    train = FrameDataset(path, mix, 'train', policies)
    val = FrameDataset(path, mix, 'val', policies, (64, 64))
    assert len(train) == 10 + 4 and len(val) == 2 + 2
    for i in range(len(train)):
        x, t, sample = train[i]
        assert train.describe(sample).count(',') == 2
        assert x.shape == (9, 64, 64) and x.dtype == torch.uint8 and t.shape == (1, 1, 1)
        assert 0 <= t.item() <= 1
    x0, t0, _ = val[3]
    x1, t1, _ = val[3]
    assert torch.equal(x0, x1) and t0.item() == t1.item() == 0.5


def test_triplet_is_ordered_and_reverse_flips_timestep(root):
    path, policies = root
    train = FrameDataset(path, parse_mix('vimeo_triplet'), 'train', policies)
    seen = set()
    for _ in range(200):
        _, t, _ = train[0]
        seen.add(round(t.item(), 3))
    assert seen == {0.5}  # 1 - 0.5


def test_sampler_is_deterministic_and_covers_the_mix(root):
    path, policies = root
    mix = parse_mix('vimeo_triplet:1,seven:1.5')
    train = FrameDataset(path, mix, 'train', policies)
    shards = [MixSampler(train, mix, r, 2, 5) for r in range(2)]
    assert len(shards[0]) == len(shards[1]) == 8  # (10 + round(1.5 * 4)) / 2 ranks
    a = [list(s) for s in shards]
    for s in shards:
        s.set_epoch(1)
    b = [list(s) for s in shards]
    assert a != b
    again = MixSampler(train, mix, 0, 2, 5)
    again.set_epoch(1)
    assert list(again) == b[0]


def test_sampler_pads_to_whole_batches_only_when_asked(root):
    path, policies = root
    mix = parse_mix('vimeo_triplet:1,seven:1.5')
    train = FrameDataset(path, mix, 'train', policies)
    plain = MixSampler(train, mix, 0, 1, 5)
    padded = MixSampler(train, mix, 0, 1, 5, batch_size=8)
    assert len(plain) == 16 and len(padded) == 16
    odd = MixSampler(train, mix, 0, 2, 5, batch_size=3)
    assert len(odd) == 9 and len(list(odd)) == 9  # 8 per rank, padded to 3 whole batches
    assert len(MixSampler(train, mix, 0, 2, 5)) == 8


def test_vimeo_converter(tmp_path):
    import cv2

    src = tmp_path / 'vimeo'
    names = [f'00001/{i:04d}' for i in range(1, 21)]
    for n in names:
        os.makedirs(src / 'sequences' / n)
        for k in (1, 2, 3):
            cv2.imwrite(str(src / 'sequences' / n / f'im{k}.png'), np.zeros((8, 12, 3), np.uint8))
    (src / 'tri_trainlist.txt').write_text('\n'.join(names) + '\n')
    out = tmp_path / 'out'
    subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, 'scripts', 'make_vimeo_index.py'),
            '--src',
            str(src),
            '--out',
            str(out),
        ],
        check=True,
    )
    rows = [json.loads(line) for line in (out / 'index.jsonl').read_text().splitlines()]
    assert len(rows) == 20 and [r['split'] for r in rows].count('val') == 1
    assert rows[0] == {
        'seq': '00001_0001',
        'n': 3,
        'ext': 'png',
        'h': 8,
        'w': 12,
        'fps': None,
        'split': 'train',
    }
    assert os.path.islink(out / '00001_0001' / '00002.png')


def test_stack_below_is_channel_reversal_first_and_flip_after():
    img = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    first = FrameDataset.stack_below([img], reverse_channels=True)[0]
    retry = FrameDataset.stack_below([img], reverse_channels=False)[0]
    assert first.shape == retry.shape == (4, 3, 3)
    assert np.array_equal(first[:2], img) and np.array_equal(retry[:2], img)
    assert np.array_equal(first[2:], img[:, :, ::-1])  # colour channels reversed
    assert np.array_equal(retry[2:], img[:, ::-1, :])  # horizontally mirrored


def test_height_padding_mode_follows_the_attempt(tmp_path, monkeypatch):
    """A static pair is replaced by the next sequence; only the first attempt reverses channels."""
    root = str(tmp_path)
    rng = np.random.default_rng(0)
    import cv2

    rows = []
    for i, static in enumerate((True, False)):
        seq = f's{i}'
        os.makedirs(os.path.join(root, 'pad', seq))
        base = rng.integers(0, 255, (40, 96, 3), dtype=np.uint8)
        for k in range(3):
            frame = base if static else np.roll(base, 5 * k, axis=1)
            cv2.imwrite(os.path.join(root, 'pad', seq, f'{k:05d}.png'), frame)
        rows.append({'seq': seq, 'n': 3, 'ext': 'png', 'h': 40, 'w': 96, 'fps': None})
    with open(os.path.join(root, 'pad', 'index.jsonl'), 'w') as f:
        f.writelines(json.dumps({**r, 'split': 'train'}) + '\n' for r in rows)
    policies = os.path.join(root, 'datasets.toml')
    with open(policies, 'w') as f:
        f.write(
            '[defaults]\ncrop = 64\nmirror_pad_below = 64\nmin_mean_diff = 0.005\n'
            'interp = "linear"\nallow_repeat = false\n[pad]\nwindow = 3\n'
        )
    modes = []
    original = FrameDataset.stack_below
    monkeypatch.setattr(
        FrameDataset,
        'stack_below',
        staticmethod(
            lambda imgs, reverse_channels: (
                modes.append(reverse_channels),
                original(imgs, reverse_channels),
            )[1]
        ),
    )
    train = FrameDataset(root, parse_mix('pad'), 'train', policies)
    train[0]
    assert modes == [True, False]


@pytest.mark.parametrize('workers', [0, 2])
def test_resume_keeps_augmentation_order_across_multiple_pauses(root, workers):
    import random
    from itertools import islice

    from torch.utils.data import DataLoader

    from model.train_loader import TrainingLoader

    path, policies = root
    mix = parse_mix('vimeo_triplet,seven')
    dataset = FrameDataset(path, mix, 'train', policies)
    sampler = MixSampler(dataset, mix, 0, 1, 42)
    sampler.set_epoch(4)
    original = DataLoader(
        dataset, batch_size=2, sampler=sampler, num_workers=workers, drop_last=True
    )
    before = random.getstate()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(411)
        expected = list(original)
        final_rng = torch.get_rng_state()
        random.setstate(before)
        torch.manual_seed(411)
        received, saved = [], None
        for length in (1, 2, 4):
            loader = TrainingLoader(dataset, sampler, 2, workers)
            received.extend(islice(loader.epoch(4, len(received), saved), length))
            saved = loader.state_dict()
        assert torch.equal(torch.get_rng_state(), final_rng)
        torch.testing.assert_close(received, expected, rtol=0, atol=0)
    random.setstate(before)


def write_weights(path, dataset, weight):
    rows = [
        {'dataset': dataset.names[d], 'seq': row['seq'], 'weight': weight(d, row['seq'])}
        for d, row in dataset.entries
    ]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return str(path)


def test_sample_weights_set_how_often_a_sequence_is_drawn(root, tmp_path):
    path, policies = root
    mix = parse_mix('vimeo_triplet:3,seven:1.5')
    plain = FrameDataset(path, mix, 'train', policies)
    heavy = {'s000': 4.0, 's001': 0.0}
    file = write_weights(tmp_path / 'w.jsonl', plain, lambda d, seq: heavy.get(seq, 1.0))
    train = FrameDataset(path, mix, 'train', policies, sample_weights=file)
    drawn = np.zeros((40, len(train)), int)
    for epoch in range(40):
        ranks = [MixSampler(train, mix, r, 2, 5) for r in range(2)]
        for sampler in ranks:
            sampler.set_epoch(epoch)
        order = [i for sampler in ranks for i in sampler]
        assert len(order) == 36  # as many as without weights: 3 x 10 + 1.5 x 4
        drawn[epoch] = np.bincount(order, minlength=len(train))
    # 30 draws over weights 4, 0, 8 x 1 and 6 over 4, 0, 1, 1: every epoch gives the expectation rounded down or up
    expected = np.array([10, 0, *[2.5] * 8, 4, 0, 1, 1])
    assert (np.abs(drawn - expected) < 1 + 1e-9).all()
    np.testing.assert_allclose(drawn.mean(0), expected, atol=0.3)
    again = MixSampler(train, mix, 1, 2, 5)
    again.set_epoch(39)
    assert list(again) == list(ranks[1])


def test_equal_sample_weights_draw_every_sequence_as_often_as_none(root, tmp_path):
    path, policies = root
    mix = parse_mix('vimeo_triplet:2,seven:1')
    plain = FrameDataset(path, mix, 'train', policies)
    file = write_weights(tmp_path / 'w.jsonl', plain, lambda d, seq: 0.7)
    train = FrameDataset(path, mix, 'train', policies, sample_weights=file)
    counts = [np.bincount(list(MixSampler(d, mix, 0, 1, 5))).tolist() for d in (plain, train)]
    assert counts[0] == counts[1] == [2] * 10 + [1] * 4


def test_a_static_pair_is_not_replaced_by_an_excluded_sequence(root, tmp_path, monkeypatch):
    path, policies = root
    mix = parse_mix('vimeo_triplet')
    plain = FrameDataset(path, mix, 'train', policies)
    file = write_weights(tmp_path / 'w.jsonl', plain, lambda d, seq: float(seq != 's001'))
    train = FrameDataset(path, mix, 'train', policies, sample_weights=file)
    train.policies[0]['min_mean_diff'] = 0.005
    read = FrameDataset.read_frame
    still = lambda self, ds, row, k: read(self, ds, row, 0 if row['seq'] == 's000' else k)
    monkeypatch.setattr(FrameDataset, 'read_frame', still)
    assert train[0][2][0].item() == 2


def test_sample_weights_must_name_every_training_sequence(root, tmp_path):
    path, policies = root
    mix = parse_mix('vimeo_triplet')
    file = tmp_path / 'w.jsonl'
    write_weights(file, FrameDataset(path, mix, 'train', policies), lambda d, seq: 1.0)
    lines = file.read_text().splitlines()
    for text, message in (
        ('\n'.join(lines[1:]), 'no weight for 1 of 10'),
        ('\n'.join([*lines, lines[0]]), 'listed twice'),
        ('\n'.join(lines).replace('1.0', '-1.0', 1), 'bad weight'),
        ('\n'.join(lines).replace('1.0', '0.0'), 'only zero weights'),
    ):
        file.write_text(text)
        with pytest.raises(ValueError, match=message):
            FrameDataset(path, mix, 'train', policies, sample_weights=str(file))
