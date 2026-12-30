"""The picture between two pictures.

python example/interpolate.py example/first.jpg example/second.jpg middle.png
python example/interpolate.py example/first.jpg example/second.jpg quarter.png --t 0.25 --level 480/3
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rife import LEVELS, RIFE

WEIGHTS = ROOT / 'weights' / 'rife-4.25-lite-enhanced-20261223.safetensors'


def read(path):
    return torch.from_numpy(np.array(Image.open(path).convert('RGB'))).permute(2, 0, 1)[None] / 255


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('first')
    ap.add_argument('second')
    ap.add_argument('out')
    ap.add_argument('--t', type=float, default=0.5, help='time of the new picture: 0 is the first one, 1 the second')
    ap.add_argument('--level', choices=LEVELS, default='720/4', help='from fast to thorough')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    net = RIFE.load(WEIGHTS, a.device)
    first, second = (read(path).to(a.device) for path in (a.first, a.second))
    if first.shape != second.shape:
        ap.error('the two pictures differ in size')
    out = net(first, second, a.t, a.level)
    Image.fromarray((out[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()).save(a.out)


if __name__ == '__main__':
    main()
