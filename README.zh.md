# RIFE-Next

[English](README.md)

在视频的两帧之间补出新画面的神经网络，可用于 PyTorch、ONNX 和 LiteRT。它以 hzwer 的 [RIFE](https://github.com/hzwer/Practical-RIFE) 4.25.lite 为基础，不是 RIFE 的官方后续版本。

**同一份权重，运行时再选计算量：** 网络看多大的画面、算到第几级结束，都可以选。慢的 GPU 和快的 GPU 用的是同一份权重。

这份权重就是 [rife.cpp](https://github.com/playeriv65/rife.cpp) 自带的模型 `4.25.lite-exits`，是实验性的原型。这个仓库只有模型，不需要 rife.cpp 引擎。

## 文件

| 文件 | 用于 | |
|---|---|---|
| [weights/rife-4.25.lite-exits.safetensors](weights/rife-4.25.lite-exits.safetensors) | PyTorch，配合 [rife.py](rife.py) | fp32，22 MB，在仓库里 |
| `rife-720-4.onnx`、`rife-720-3.onnx`、`rife-480-3.onnx` | ONNX，opset 18 | 任意画面尺寸，每个文件一个级别 |
| `rife-1920x1080-720-4.onnx` | ONNX，opset 18 | 固定 1920x1080 |
| `rife-1024x576-720-3.tflite`、`rife-1024x576-720-4.tflite`、`rife-1920x1080-720-3.tflite`、`rife-1920x1080-720-4.tflite` | LiteRT，GPU | fp16 权重，每个文件一种尺寸和级别 |
| `rife-1024x576-720-3-cpu.tflite`、`rife-1024x576-720-4-cpu.tflite` | LiteRT，CPU | 同上，只用内置算子 |
| [rife-4.25.lite-exits.gguf](https://github.com/playeriv65/rife.cpp/releases/tag/models-20261223) | rife.cpp | fp16 |
| `flownet.pkl` | 训练 | 包含只在训练时用到的部分 |

除第一个和 GGUF 以外，都在 [Release](https://github.com/playeriv65/RIFE-Next/releases/latest) 里。各种格式算出的画面都和 `rife.py` 一致，由 [tests/test_formats.py](tests/test_formats.py) 逐一比较。

## PyTorch

```
pip install torch numpy pillow safetensors
python example/interpolate.py example/first.jpg example/second.jpg middle.png
python example/interpolate.py example/first.jpg example/second.jpg quarter.png --t 0.25 --level 480/3
```

整个网络都在 `rife.py` 这一个文件里：

```python
from rife import RIFE

net = RIFE.load('weights/rife-4.25.lite-exits.safetensors', 'cuda')
new = net(first, second, t=0.5, level='720/4')  # RGB，[1, 3, H, W]，0 到 1，任意尺寸
```

`t` 是新画面的时刻：0 是第一帧，1 是第二帧。

## 级别

级别写成“网络最多看到的行数/算到第几级”。输出始终是原尺寸：网络只负责找出运动，新画面从两张原图里取像素。

| 级别 | |
|---|---|
| `360/3` | 最快 |
| `480/3` | |
| `720/3` | |
| `720/4` | 1080 行以内的画面默认用它 |
| `1080/3`、`1080/4` | 用于超过 1080 行的画面 |
| `all/4` | 整幅画面跑完整个网络 |

1080p 下 `all/4` 不比 `720/4` 好：LPIPS（衡量看得见的误差）在 4237 对画面上的均值相同，都是 0.0399。4K 用 1000 帧测，和 `all/4` 相比的百分比及标准误，正数表示更差：

| 4K | LPIPS | FloLPIPS |
|---|---:|---:|
| `480/3` | +3.0 ± 0.5 | -0.4 ± 0.9 |
| `720/3` | +1.3 ± 0.4 | -2.4 ± 0.8 |
| `720/4` | +0.7 ± 0.5 | -3.3 ± 0.8 |
| `1080/3` | +0.3 ± 0.3 | -3.1 ± 0.9 |
| `1080/4` | -0.4 ± 0.3 | -3.7 ± 0.9 |

这些是 rife.cpp 的测量结果，出自它的 [docs/levels.md](https://github.com/playeriv65/rife.cpp/blob/main/docs/levels.md)。

和 rife.cpp 一样，运动会在原尺寸画面上再修正一次，`refine=False` 可以关掉。LiteRT 文件没有这一步，因为 LiteRT 的 GPU delegate 缺少其中两个算子。

## 速度

在 Quadro RTX 6000 上补一张 1080p 画面，rife.cpp 用原版 4.25.lite 要 2.6 ms，用这个模型的 `720/4` 要 1.4 ms，`720/3` 要 1.0 ms。更多设备和测法见 [rife.cpp](https://github.com/playeriv65/rife.cpp/blob/main/README.zh.md#速度)。

## 和 RIFE 4.25.lite 的区别

- **可以在五级里的第四级之后结束。** 原版只针对最后一级的画面训练。这里第 2、3 级（从 0 数起）的画面在感知损失里和最后一级同样重要，所以 `/3` 也能得到好的画面。
- **网络只看亮度**，不看颜色。新画面是彩色的，因为像素取自原图。
- **全分辨率上的计算更少。** 画面特征的宽高减半；最后一级只有两张画面按全分辨率读入，其余每隔一个像素读一个，运动在 1/4 的网格上输出。
- **取像素用三次 B 样条**，原版用双线性。在 rife.cpp 里改用双线性，LPIPS 会高 38%（[docs/levels.md](https://github.com/playeriv65/rife.cpp/blob/main/docs/levels.md)）。

从 4.25.lite 的权重开始，在 Vimeo90K（septuplet）、ATD-12K 和 Adobe240 上训练了 10 轮。

## ONNX

输入 `first`、`second`（[1, 3, H, W]，RGB，0 到 1）和 `t`（[1]），输出 `middle`。取像素用 GridSample，ONNX 从 opset 16 起支持。转换其他级别和尺寸：

```
python tools/to_onnx.py 360/3 rife-360-3.onnx
python tools/to_onnx.py 720/4 rife-2560x1440-720-4.onnx --size 2560x1440
```

## LiteRT

输入依次是第一张画面、第二张画面（[1, H, W, 3]，RGB，0 到 1）和时刻（[1, 1, 1, 1]），输出 [1, H, W, 3]。

- 按算出的位置取像素用的是 `Resampler`，这是 LiteRT 的 GPU delegate 自带的自定义算子；CPU 上没有它，所以另有 `-cpu` 文件。
- **GPU 要设成 32 位浮点**（`setPrecisionLossAllowed(false)`，新接口是 `enforce_f32` 或精度 FP32）。16 位浮点在 1024 像素以后只能表示整数位置，新画面会明显出错。
- **一个文件只对应一种画面尺寸和一个级别。** 其他的用 `tools/to_litert.py` 转换，命令见下。
- 在 Quadro RTX 6000 上和 PyTorch 对比（LiteRT 2.5.0，WebGPU，2026-12-29）：全部算子在 GPU 上，32 位时最大误差 0.0007（满幅为 1）。

在 OnePlus 15（骁龙 8 Elite Gen 5）的 GPU 上补一张画面的时间，32 位浮点，全部算子在 GPU 上，2026-12-29 测。包含画面传到 GPU 和传回，不包含 Android Bitmap 的转换：

| | `720/3` | `720/4` |
|---|---:|---:|
| 1024x576 | 196 ms | 252 ms |
| 1920x1080 | 417 ms | 511 ms |

```
pip install litert-torch==0.12.0
python tools/to_litert.py 1920x1080 480/3 rife-1920x1080-480-3.tflite
tools/phone.sh rife-1920x1080-480-3.tflite      通过 adb 在 Android 手机上测速
```

## 训练

[training](training) 是训练出这份权重的代码，保留了提交历史。

## 许可证

MIT，见 [LICENSE](LICENSE)。网络、原版权重和训练代码的起点来自 hzwer 等人的 [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) 和 [ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE)，MIT。
`example` 里的图片是 Tears of Steel 的两帧，(CC) Blender Foundation | mango.blender.org，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)，经过裁剪和缩小。
