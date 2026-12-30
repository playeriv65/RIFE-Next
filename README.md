# RIFE-Next

[中文](README.zh.md)

A faster and more flexible [RIFE](https://github.com/hzwer/Practical-RIFE) for real-time video frame interpolation. The model here is **RIFE 4.25 lite enhanced**: the weights of RIFE 4.25 lite, fine-tuned. One set of weights runs at different costs: how large a picture the network sees and how many of its five blocks run is chosen at run time, so the same model serves phones, integrated graphics and desktop cards.

![A man walks along a canal, left as filmed with 24 frames per second, right with new frames at 60](docs/images/film.webp)

<sub>Left the original, right with new frames (`720/4`). [Tears of Steel](https://mango.blender.org), (CC) Blender Foundation | mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), cut and reduced.</sub>

One new frame at 1080p: ms on three devices, and LPIPS, a measure of visible errors. Lower is better; in brackets the difference to RIFE 4.25 lite over 4237 pairs of frames ([docs/quality.md](docs/quality.md)):

| | lines seen | blocks run | Quadro RTX 6000 (2018) | Radeon 780M, laptop | OnePlus 15, phone | LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| RIFE 4.25 lite | all | 5 | 2.60 | 14.2 | 17.3 | 0.0426 |
| RIFE 4.25 lite enhanced `all/4` | all | 5 | 2.15 | 11.1 | 14.6 | 0.0395 (−7.4%) |
| RIFE 4.25 lite enhanced `720/4`, the default | 720 | 5 | 1.41 | 6.2 | 8.3 | 0.0396 (−7.1%) |
| RIFE 4.25 lite enhanced `720/3` | 720 | 4 | 1.02 | 3.9 | 6.0 | 0.0401 (−5.9%) |
| RIFE 4.25 lite enhanced `480/3` | 480 | 4 | 0.85 | 2.9 | 4.6 | 0.0409 (−4.1%) |
| RIFE 4.25 lite enhanced `360/3` | 360 | 4 | 0.73 | 2.6 | 3.8 | 0.0416 (−2.5%) |

All times were measured with [rife.cpp](https://github.com/playeriv65/rife.cpp), our C++ engine, which has this model built in ([details](https://github.com/playeriv65/rife.cpp/blob/main/docs/vulkan.md#one-new-frame-end-to-end-2026-12-28)). With PyTorch, RIFE 4.25 lite takes 16.6 ms on the same Quadro.

## Levels

`720/3` means: the network sees at most 720 lines of the picture and stops after block 3. Blocks are counted from 0, so four of the five run. The new frame always has the full size, because its pixels come from the two original frames.

For frames of more than 1080 lines there are also `1080/3` and `1080/4`. At 1080p `all/4` looks no better than `720/4`; at 4K the levels from `480/3` to `1080/4` lie within 4% of `all/4` in LPIPS: [docs/quality.md](docs/quality.md).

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

net = RIFE.load('weights/rife-4.25-lite-enhanced-20261223.safetensors', 'cuda')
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

For Android, on the GPU. The [release](https://github.com/playeriv65/RIFE-Next/releases/latest) has

- `rife-any-all-3.tflite` and `rife-any-all-4.tflite` for frames of any size: four or five blocks, the network sees all lines.
- `rife-1920x1080-720-3.tflite` and `rife-1920x1080-720-4.tflite` for that size only; the network sees 720 lines.

One new frame on a OnePlus 15 (Snapdragon 8 Elite Gen 5), 2026-12-29, 32-bit floats, all operators on the GPU, without the copies of the pictures:

| | four blocks | five blocks |
|---|---:|---:|
| `any`, 853x479 | 90 ms | 97 ms |
| `any`, 1024x576 | 172 ms | 168 ms |
| `1920x1080`, 720 lines | 393 ms | 452 ms |

**Any size.** The files have 1024x576. For another size a few numbers in them have to be changed before they are loaded; a table at the end of the file says which. In Kotlin:

```kotlin
fun resized(file: ByteArray, width: Int, height: Int): ByteArray {
    val numbers = ByteBuffer.wrap(file.copyOf()).order(ByteOrder.LITTLE_ENDIAN)
    val sizes = intArrayOf(width, height, (width + 127) / 128 * 128, (height + 127) / 128 * 128)
    val end = file.size - 4
    for (row in end - 16 * numbers.getInt(end) until end step 16) {
        val (at, of, shift, more) = List(4) { numbers.getInt(row + 4 * it) }
        numbers.putInt(at, (sizes[of] shr shift) + more)
    }
    return numbers.array()
}
```

Write the result to a file and open that as the model. After a change of size this takes about 2 seconds on the phone above. In Python: `python tools/resize_litert.py rife-any-all-3.tflite 853x480 out.tflite`. `resizeInput` does not work, because LiteRT does not know the size of what `Resampler` returns.

- Inputs: the first picture, the second ([1, H, W, 3], RGB, 0 to 1) and the time ([1, 1, 1, 1]). Output: [1, H, W, 3].
- **Ask the GPU for 32-bit floats**: `setPrecisionLossAllowed(false)`, in the newer interface precision FP32. 16 bits cannot hold the places of the pixels, and the new frame gets visibly wrong.
- Files ending in `-cpu` are for the processor and have one size. The others use `Resampler`, an operator that only LiteRT's GPU delegate has.
- These files leave out the last correction of the optical flow (below), for which the delegate lacks two operators.

Fewer lines at another size:

```
pip install litert-torch==0.12.0
python tools/to_litert.py 1280x720 480/3 rife-1280x720-480-3.tflite
```

## What is new

- **It can stop after four blocks.** RIFE is trained for the picture after its last block. Here the pictures after the third and fourth block count as much in the perceptual loss, so stopping after four gives a good frame.
- **The network sees brightness only.** The new frame has its colours from the original ones.
- **Less work at full resolution.** Features have half the width and height of the picture. The last block reads only the two pictures in full, everything else at every second pixel, and returns the optical flow on a grid of 1/4.
- **Sharper sampling.** Pixels are read with a cubic B-spline. With bilinear sampling, as in RIFE, LPIPS is 38% higher ([measurement](https://github.com/playeriv65/rife.cpp/blob/main/docs/levels.md#what-each-part-of-the-engine-is-worth)).
- **A last correction of the optical flow** on the full frames, by least squares, without weights. `refine=False` turns it off.

## Training

RIFE 4.25 lite enhanced was trained for 10 epochs from the weights of RIFE 4.25 lite; a model trained longer follows. [training](training) has the code, with its history, and the commands. `flownet.pkl` in the release is these weights with the parts that only training uses, to train on from there.

## Acknowledgements

RIFE-Next builds on [RIFE](https://arxiv.org/abs/2011.06294) by Zhewei Huang, Tianyuan Zhang, Wen Heng, Boxin Shi and Shuchang Zhou: the network and the first weights come from [Practical-RIFE](https://github.com/hzwer/Practical-RIFE), the training code from [ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE). Thanks to hzwer and all who worked on them.

Trained on [Vimeo90K](http://toflow.csail.mit.edu/), [ATD-12K](https://github.com/lisiyao21/AnimeInterp) and [Adobe240](https://www.cs.ubc.ca/labs/imager/tr/2017/DeepVideoDeblurring/).

## License

[MIT](LICENSE). The pictures in `example` are from Tears of Steel too, with the credit and licence above.
