# RIFE-Next

[中文](README.zh.md)

RIFE-Next is a faster and more flexible [RIFE](https://github.com/hzwer/Practical-RIFE) for real-time video frame interpolation. One set of weights runs at different costs: how large a picture the network sees and how many of its five blocks run is chosen at run time, so the same model serves phones, integrated graphics and desktop cards.

![A man walks along a canal, left as filmed with 24 frames per second, right with new frames at 60](docs/images/film.webp)

<sub>Left the original, right with new frames (`720/4`). [Tears of Steel](https://mango.blender.org), (CC) Blender Foundation | mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), cut and reduced.</sub>

One new frame at 1080p, in ms:

| | lines seen | blocks run | Quadro RTX 6000 (2018) | Radeon 780M, laptop | OnePlus 15, phone |
|---|---:|---:|---:|---:|---:|
| RIFE 4.25 lite | all | 5 | 2.60 | | |
| RIFE-Next `all/4` | all | 5 | 2.15 | 11.1 | 14.6 |
| RIFE-Next `720/4`, the default | 720 | 5 | 1.41 | 6.2 | 8.3 |
| RIFE-Next `720/3` | 720 | 4 | 1.02 | 3.9 | 6.0 |
| RIFE-Next `480/3` | 480 | 4 | 0.85 | 2.9 | 4.6 |
| RIFE-Next `360/3` | 360 | 4 | 0.73 | 2.6 | 3.8 |

All rows were measured with [rife.cpp](https://github.com/playeriv65/rife.cpp), our C++ engine, which has this model built in ([details](https://github.com/playeriv65/rife.cpp/blob/main/docs/vulkan.md#one-new-frame-end-to-end-2026-12-28)). With PyTorch, RIFE 4.25 lite takes 16.6 ms on the same Quadro.

## Levels

`720/3` means: the network sees at most 720 lines of the picture and stops after block 3. Blocks are counted from 0, so four of the five run. The new frame always has the full size, because its pixels come from the two original frames.

For frames of more than 1080 lines there are also `1080/3` and `1080/4`. At 1080p `all/4` looks no better than `720/4`; at 4K the levels from `480/3` to `1080/4` lie within 3% of `all/4` in LPIPS: [docs/quality.md](docs/quality.md).

## PyTorch

```
git clone https://github.com/playeriv65/RIFE-Next
cd RIFE-Next
pip install torch numpy pillow safetensors
python example/interpolate.py example/first.jpg example/second.jpg middle.png
python example/interpolate.py example/first.jpg example/second.jpg quarter.png --t 0.25 --level 480/3
```

The weights are in the repository (22 MB), and [rife.py](rife.py) is the whole network in one file:

```python
from rife import RIFE

net = RIFE.load('weights/rife-4.25.lite-exits.safetensors', 'cuda')
new = net(first, second, t=0.5, level='720/4')  # RGB, [1, 3, H, W], 0 to 1, any size
```

`t` is the time of the new frame: 0 is the first frame, 1 the second.

## ONNX

The [release](https://github.com/playeriv65/RIFE-Next/releases/latest) has `rife-720-4.onnx`, `rife-720-3.onnx` and `rife-480-3.onnx` for frames of any size, and `rife-1920x1080-720-4.onnx` for one size. Opset 18. Inputs `first` and `second` ([1, 3, H, W], RGB, 0 to 1) and `t` ([1]), output `middle`. Other levels and sizes:

```
pip install onnx onnxscript
python tools/to_onnx.py 360/3 rife-360-3.onnx
python tools/to_onnx.py 720/4 rife-2560x1440-720-4.onnx --size 2560x1440
```

## LiteRT

For Android. One file has one picture size and one level. The [release](https://github.com/playeriv65/RIFE-Next/releases/latest) has 1024x576 and 1920x1080, each at `720/3` and `720/4`. All operators run on the GPU. One new frame on a OnePlus 15 (Snapdragon 8 Elite Gen 5), 2026-12-29, with the copies to the GPU and back, without converting Android bitmaps:

| | `720/3` | `720/4` |
|---|---:|---:|
| 1024x576 | 196 ms | 252 ms |
| 1920x1080 | 417 ms | 511 ms |

- Inputs: the first picture, the second ([1, H, W, 3], RGB, 0 to 1) and the time ([1, 1, 1, 1]). Output: [1, H, W, 3].
- **Ask the GPU for 32-bit floats**: `setPrecisionLossAllowed(false)`, in the newer interface precision FP32. 16 bits cannot hold the places of the pixels, and the new frame gets visibly wrong.
- Files ending in `-cpu` are for the processor. The others use `Resampler`, an operator that only LiteRT's GPU delegate has.
- These files leave out the last correction of the motion (below), for which the delegate lacks two operators.

Another size or level:

```
pip install litert-torch==0.12.0
python tools/to_litert.py 1280x720 480/3 rife-1280x720-480-3.tflite
```

## What is new

- **It can stop after four blocks.** RIFE is trained for the picture after its last block. Here the pictures after the third and fourth block count as much in the perceptual loss, so stopping after four gives a good frame.
- **The network sees brightness only.** The new frame has its colours from the original ones.
- **Less work at full resolution.** Features have half the width and height of the picture. The last block reads only the two pictures in full, everything else at every second pixel, and returns the motion on a grid of 1/4.
- **Sharper sampling.** Pixels are read with a cubic B-spline. With bilinear sampling, as in RIFE, LPIPS is 38% higher ([measurement](https://github.com/playeriv65/rife.cpp/blob/main/docs/levels.md#what-each-part-of-the-engine-is-worth)).
- **A last correction of the motion** on the full frames, by least squares, without weights. `refine=False` turns it off.

## Training

These first weights were trained for 10 epochs from those of RIFE 4.25 lite; a model trained longer follows. [training](training) has the code, with its history, and the commands. `flownet.pkl` in the release is these weights with the parts that only training uses, to train on from there.

## Acknowledgements

RIFE-Next builds on [RIFE](https://arxiv.org/abs/2011.06294) by Zhewei Huang, Tianyuan Zhang, Wen Heng, Boxin Shi and Shuchang Zhou: the network and the first weights come from [Practical-RIFE](https://github.com/hzwer/Practical-RIFE), the training code from [ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE). Thanks to hzwer and all who worked on them.

Trained on [Vimeo90K](http://toflow.csail.mit.edu/), [ATD-12K](https://github.com/lisiyao21/AnimeInterp) and [Adobe240](https://www.cs.ubc.ca/labs/imager/tr/2017/DeepVideoDeblurring/).

## License

[MIT](LICENSE). The pictures in `example` are from Tears of Steel too, with the credit and licence above.
