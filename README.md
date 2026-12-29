# RIFE-Next

[中文](README.zh.md)

A network that makes new frames between two frames of a video, for PyTorch, ONNX and LiteRT. It builds on [RIFE](https://github.com/hzwer/Practical-RIFE) 4.25.lite by hzwer and is not its official successor.

**The amount of computation is chosen at run time, from one set of weights:** how large the picture is that the network sees, and after which block it stops. A slow GPU and a fast one use the same weights.

The weights are the model `4.25.lite-exits` of [rife.cpp](https://github.com/playeriv65/rife.cpp), an experimental prototype. This repository has it without that engine.

## Files

| file | for | |
|---|---|---|
| [weights/rife-4.25.lite-exits.safetensors](weights/rife-4.25.lite-exits.safetensors) | PyTorch, with [rife.py](rife.py) | fp32, 22 MB, in this repository |
| `rife-720-4.onnx`, `rife-720-3.onnx`, `rife-480-3.onnx` | ONNX, opset 18 | frames of any size, one level per file |
| `rife-1920x1080-720-4.onnx` | ONNX, opset 18 | frames of 1920x1080 |
| `rife-1024x576-720-3.tflite`, `rife-1024x576-720-4.tflite`, `rife-1920x1080-720-3.tflite`, `rife-1920x1080-720-4.tflite` | LiteRT on a GPU | fp16 weights, one size and level per file |
| `rife-1024x576-720-3-cpu.tflite`, `rife-1024x576-720-4-cpu.tflite` | LiteRT on the processor | the same with built-in operators only |
| [rife-4.25.lite-exits.gguf](https://github.com/playeriv65/rife.cpp/releases/tag/models-20261223) | rife.cpp | fp16 |
| `flownet.pkl` | training | with the parts that only training uses |

All but the first and the GGUF are in the [release](https://github.com/playeriv65/RIFE-Next/releases/latest). Every format computes the picture of `rife.py`; [tests/test_formats.py](tests/test_formats.py) compares them.

## PyTorch

```
pip install torch numpy pillow safetensors
python example/interpolate.py example/first.jpg example/second.jpg middle.png
python example/interpolate.py example/first.jpg example/second.jpg quarter.png --t 0.25 --level 480/3
```

`rife.py` is the whole network in one file:

```python
from rife import RIFE

net = RIFE.load('weights/rife-4.25.lite-exits.safetensors', 'cuda')
new = net(first, second, t=0.5, level='720/4')  # RGB, [1, 3, H, W], 0 to 1, any size
```

`t` is the time of the new frame: 0 is the first frame, 1 the second.

## Levels

A level is the most lines of the picture that the network sees, and the block after which it stops. The new frame always has the full size: the network finds the motion, and the frame is sampled from the two original ones.

| level | |
|---|---|
| `360/3` | the fastest |
| `480/3` | |
| `720/3` | |
| `720/4` | the default for frames of up to 1080 lines |
| `1080/3`, `1080/4` | for frames of more than 1080 lines |
| `all/4` | the whole network on the whole picture |

At 1080p `all/4` is no better than `720/4`: LPIPS, a measure of visible errors, has the same mean over 4237 pairs, 0.0399. At 4K, on 1000 frames, against `all/4` in percent with the standard error, + is worse:

| 4K | LPIPS | FloLPIPS |
|---|---:|---:|
| `480/3` | +3.0 ± 0.5 | -0.4 ± 0.9 |
| `720/3` | +1.3 ± 0.4 | -2.4 ± 0.8 |
| `720/4` | +0.7 ± 0.5 | -3.3 ± 0.8 |
| `1080/3` | +0.3 ± 0.3 | -3.1 ± 0.9 |
| `1080/4` | -0.4 ± 0.3 | -3.7 ± 0.9 |

These are measurements of rife.cpp, from its [docs/levels.md](https://github.com/playeriv65/rife.cpp/blob/main/docs/levels.md).

The motion is corrected once more on the full frames, as in rife.cpp; `refine=False` leaves that out. The LiteRT files do not have it, because LiteRT's GPU delegate lacks two of the operators.

## Speed

One new frame at 1080p on a Quadro RTX 6000 takes rife.cpp 2.6 ms with the original 4.25.lite, 1.4 ms with this model at `720/4` and 1.0 ms at `720/3`. More devices and how it was measured: [rife.cpp](https://github.com/playeriv65/rife.cpp#speed).

## What differs from RIFE 4.25.lite

- **It can stop after the fourth of its five blocks.** The original is trained for the picture after the last block. Here the pictures after blocks 2 and 3 (counted from 0) count as much in the perceptual loss, so that `/3` gives a good frame too.
- **It sees brightness only**, not colour. The new frame is in colour, because it is sampled from the original frames.
- **Less work at full resolution.** The features of the pictures have half their width and height, and the last block reads only the two pictures at full resolution, everything else at every second pixel. It returns the motion on a grid of 1/4.
- **Frames are sampled with a cubic B-spline**, the original samples bilinearly. In rife.cpp bilinear sampling has 38% more LPIPS ([docs/levels.md](https://github.com/playeriv65/rife.cpp/blob/main/docs/levels.md)).

It was trained for 10 epochs from the weights of 4.25.lite, on Vimeo90K (septuplets), ATD-12K and Adobe240.

## ONNX

Inputs `first` and `second` ([1, 3, H, W], RGB, 0 to 1) and `t` ([1]), output `middle`. Pictures are read with GridSample, which ONNX has from opset 16 on. Other levels and sizes:

```
python tools/to_onnx.py 360/3 rife-360-3.onnx
python tools/to_onnx.py 720/4 rife-2560x1440-720-4.onnx --size 2560x1440
```

## LiteRT

Inputs: the first picture, the second ([1, H, W, 3], RGB, 0 to 1) and the time ([1, 1, 1, 1]); output [1, H, W, 3].

- Pictures are read at computed places with `Resampler`, a custom operator that LiteRT's GPU delegate brings along; the processor does not have it, hence the `-cpu` files.
- **Ask the GPU for 32-bit floats** (`setPrecisionLossAllowed(false)`, in the newer interface `enforce_f32` or precision FP32). In 16 bits a place beyond pixel 1024 is a whole number, and the new frame gets visibly wrong.
- **One file has one picture size and one level.** `tools/to_litert.py` makes others, as below.
- Compared with PyTorch on a Quadro RTX 6000 (LiteRT 2.5.0, WebGPU, 2026-12-29): all operators on the GPU, largest difference 0.0007 of 1 at 32 bits.

One new frame on a OnePlus 15 (Snapdragon 8 Elite Gen 5), GPU, 32-bit floats, all operators on the GPU, 2026-12-29. Copying to the GPU and back is included, converting Android bitmaps is not:

| | `720/3` | `720/4` |
|---|---:|---:|
| 1024x576 | 196 ms | 252 ms |
| 1920x1080 | 417 ms | 511 ms |

```
pip install litert-torch==0.12.0
python tools/to_litert.py 1920x1080 480/3 rife-1920x1080-480-3.tflite
tools/phone.sh rife-1920x1080-480-3.tflite      its speed on an Android phone, through adb
```

## Training

[training](training) has the code that made the weights, with its history.

## License

MIT, see [LICENSE](LICENSE). Network, original weights and the training code that ours began with: [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) and [ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE) by hzwer and others, MIT.
The pictures in `example` are two frames of Tears of Steel, (CC) Blender Foundation | mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), cut and reduced.
