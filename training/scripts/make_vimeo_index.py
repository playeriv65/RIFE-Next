"""Link Vimeo90K triplets into the training layout and write index.jsonl (no frame copies).

    python scripts/make_vimeo_index.py --src $RIFE_DATA_ROOT --out $RIFE_TRAIN_ROOT/vimeo_triplet

Sequence `00001/0389` becomes `00001_0389/{00000,00001,00002}.png`, symlinks to
`<src>/sequences/00001/0389/im{1,2,3}.png`. The first (1 - val_fraction) of tri_trainlist.txt is
`train`, the rest `val` (the same split the ECCV-RIFE runs used); tri_testlist.txt is the benchmark
and is not indexed.
"""

import argparse
import json
import os

from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--src', default=os.environ.get('RIFE_DATA_ROOT'), help='Vimeo triplet root'
    )
    parser.add_argument('--out', required=True)
    parser.add_argument('--val_fraction', default=0.05, type=float)
    args = parser.parse_args()
    with open(os.path.join(args.src, 'tri_trainlist.txt')) as f:
        names = [s for s in f.read().splitlines() if s.strip()]
    n_train = int(len(names) * (1 - args.val_fraction))
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for i, name in enumerate(names):
        seq = name.replace('/', '_')
        src_dir = os.path.abspath(os.path.join(args.src, 'sequences', name))
        dst_dir = os.path.join(args.out, seq)
        os.makedirs(dst_dir, exist_ok=True)
        for k in range(3):
            dst = os.path.join(dst_dir, f'{k:05d}.png')
            src = os.path.join(src_dir, f'im{k + 1}.png')
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src, dst)
        with Image.open(os.path.join(src_dir, 'im1.png')) as im:
            w, h = im.size
        rows.append(
            {
                'seq': seq,
                'n': 3,
                'ext': 'png',
                'h': h,
                'w': w,
                'fps': None,
                'split': 'train' if i < n_train else 'val',
            }
        )
    with open(os.path.join(args.out, 'index.jsonl'), 'w') as f:
        f.writelines(json.dumps(row) + '\n' for row in rows)
    print(f'{len(rows)} sequences ({n_train} train, {len(rows) - n_train} val) in {args.out}')


if __name__ == '__main__':
    main()
