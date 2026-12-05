"""Link Vimeo90K septuplets into the training layout and write index.jsonl (no frame copies).

    python scripts/make_vimeo_septuplet_index.py --src $RIFE_SEPTUPLET_ROOT \
        --triplet_src $RIFE_DATA_ROOT --crc_dir <original_crc> --out $RIFE_TRAIN_ROOT/vimeo_septuplet

Sequence `00001/0389` becomes `00001_0389/{00000..00006}.png`, symlinks to
`<src>/sequences/00001/0389/im{1..7}.png`. Training sequences come from `sep_trainlist.txt`.

Leakage control: septuplets and triplets are cut from the same videos (a triplet is frames
t, t+2, t+4 of a septuplet), so a septuplet is dropped from `train` when any of its frames is
byte-identical (CRC32 + size of the original zip members) to a frame of a triplet in
`tri_testlist.txt` or in the validation part of `tri_trainlist.txt` (the last `val_fraction`, the
split `make_vimeo_index.py` writes). Training on the result leaves the triplet test set and the
`vimeo_triplet` val split clean. `val` = whole clip folders (first path level) held out of `train`,
every `val_clip_stride`-th clip folder of the list; they are not checked against the triplet
sets and are meant for septuplet-only monitoring. The exclusion counts go to `build.json`.
"""

import argparse
import json
import os
from collections import defaultdict

from PIL import Image


def read_crc(path, prefix):
    """{(sequence dir, frame name): (crc32, size)} from a `name crc32 size` table of the zip."""
    table = {}
    with open(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            name, crc, size = line.rstrip('\n').split('\t')
            if not name.startswith(prefix) or not name.endswith('.png'):
                continue
            seq_dir, frame = name[len(prefix) :].rsplit('/', 1)
            table[(seq_dir, frame)] = (crc, int(size))
    return table


def read_list(path):
    with open(path) as f:
        return [s.strip() for s in f.read().splitlines() if s.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='Vimeo septuplet root')
    parser.add_argument(
        '--triplet_src', default=os.environ.get('RIFE_DATA_ROOT'), help='Vimeo triplet root'
    )
    parser.add_argument('--crc_dir', required=True, help='dir with the original zip CRC tables')
    parser.add_argument('--out', required=True)
    parser.add_argument('--val_fraction', default=0.05, type=float, help='triplet val fraction')
    parser.add_argument('--val_clip_stride', default=100, type=int)
    args = parser.parse_args()

    tri_train = read_list(os.path.join(args.triplet_src, 'tri_trainlist.txt'))
    tri_test = read_list(os.path.join(args.triplet_src, 'tri_testlist.txt'))
    n_tri_train = int(len(tri_train) * (1 - args.val_fraction))
    tri_val = tri_train[n_tri_train:]
    tri_crc = read_crc(
        os.path.join(args.crc_dir, 'vimeo_triplet.zip.crc32.tsv'), 'vimeo_triplet/sequences/'
    )
    sep_crc = read_crc(
        os.path.join(args.crc_dir, 'vimeo_septuplet.zip.crc32.tsv'), 'vimeo_septuplet/sequences/'
    )
    forbidden = defaultdict(set)  # frame key -> {'test', 'val'}
    for tag, names in (('test', tri_test), ('val', tri_val)):
        for name in names:
            for k in (1, 2, 3):
                forbidden[tri_crc[(name, f'im{k}.png')]].add(tag)

    names = read_list(os.path.join(args.src, 'sep_trainlist.txt'))
    clips = sorted({n.split('/')[0] for n in names})
    val_clips = set(clips[:: args.val_clip_stride])
    os.makedirs(args.out, exist_ok=True)
    rows, dropped = [], {'test': 0, 'val': 0, 'both': 0}
    n_val = 0
    for name in names:
        clip = name.split('/')[0]
        split = 'val' if clip in val_clips else 'train'
        if split == 'train':
            hits = set()
            for k in range(1, 8):
                hits |= forbidden.get(sep_crc[(name, f'im{k}.png')], set())
            if hits:
                dropped['both' if len(hits) == 2 else next(iter(hits))] += 1
                continue
        n_val += split == 'val'
        seq = name.replace('/', '_')
        src_dir = os.path.abspath(os.path.join(args.src, 'sequences', name))
        dst_dir = os.path.join(args.out, seq)
        os.makedirs(dst_dir, exist_ok=True)
        for k in range(7):
            dst = os.path.join(dst_dir, f'{k:05d}.png')
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.join(src_dir, f'im{k + 1}.png'), dst)
        rows.append(
            {'seq': seq, 'n': 7, 'ext': 'png', 'h': 256, 'w': 448, 'fps': None, 'split': split}
        )
    with Image.open(os.path.join(args.src, 'sequences', names[0], 'im1.png')) as im:
        assert im.size == (448, 256), im.size
    with open(os.path.join(args.out, 'index.jsonl'), 'w') as f:
        f.writelines(json.dumps(row) + '\n' for row in rows)
    build = {
        'source_list': 'sep_trainlist.txt',
        'list_sequences': len(names),
        'train': len(rows) - n_val,
        'val': n_val,
        'val_clip_stride': args.val_clip_stride,
        'dropped_from_train': dropped,
        'dropped_total': sum(dropped.values()),
        'triplet_test_sequences': len(tri_test),
        'triplet_val_sequences': len(tri_val),
        'exclusion_key': 'any frame with equal (CRC32, size) in a triplet test or val frame',
    }
    with open(os.path.join(args.out, 'build.json'), 'w') as f:
        json.dump(build, f, indent=1)
    print(json.dumps(build))


if __name__ == '__main__':
    main()
