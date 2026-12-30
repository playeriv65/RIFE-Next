# RIFE-Next

[English](README.md)

更快、更灵活的 [RIFE](https://github.com/hzwer/Practical-RIFE)，用于实时视频补帧。这里的模型是 **RIFE 4.25 lite enhanced**：由 RIFE 4.25 lite 的权重微调而来。同一份权重可以按不同的计算量运行：网络看多大的画面、五个模块里算几个，都在运行时选择，所以手机、核显和桌面显卡用的是同一个模型。

![一个人沿运河走，左边是每秒 24 帧的原片，右边补到每秒 60 帧](docs/images/film.webp)

<sub>左边是原片，右边补了帧（`720/4`）。[Tears of Steel](https://mango.blender.org)，(CC) Blender Foundation | mango.blender.org，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)，经过裁剪和缩小。</sub>

补一张 1080p 画面：三台设备上的时间，单位 ms；以及 LPIPS，衡量看得见的误差，越低越好，括号里是和 RIFE 4.25 lite 的差距，共 4237 对画面（[docs/quality.zh.md](docs/quality.zh.md)）：

| | 网络看的行数 | 计算的模块数 | Quadro RTX 6000（2018） | Radeon 780M，笔记本 | OnePlus 15，手机 | LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| RIFE 4.25 lite | 全部 | 5 | 2.60 | 14.2 | 17.3 | 0.0426 |
| RIFE 4.25 lite enhanced `all/4` | 全部 | 5 | 2.15 | 11.1 | 14.6 | 0.0395 (−7.4%) |
| RIFE 4.25 lite enhanced `720/4`，默认 | 720 | 5 | 1.41 | 6.2 | 8.3 | 0.0396 (−7.1%) |
| RIFE 4.25 lite enhanced `720/3` | 720 | 4 | 1.02 | 3.9 | 6.0 | 0.0401 (−5.9%) |
| RIFE 4.25 lite enhanced `480/3` | 480 | 4 | 0.85 | 2.9 | 4.6 | 0.0409 (−4.1%) |
| RIFE 4.25 lite enhanced `360/3` | 360 | 4 | 0.73 | 2.6 | 3.8 | 0.0416 (−2.5%) |

时间全部用我们的 C++ 引擎 [rife.cpp](https://github.com/playeriv65/rife.cpp) 测得，它自带这个模型（[测量方法](https://github.com/playeriv65/rife.cpp/blob/main/docs/vulkan.md#one-new-frame-end-to-end-2026-12-28)）。同一张 Quadro 上，用 PyTorch 运行 RIFE 4.25 lite 要 16.6 ms。

## 档位

`720/3` 的意思是：网络最多看 720 行的画面，算四个模块。代码里模块从 0 数起，所以写成 3；`720/4` 就是五个模块都算。新画面始终是原尺寸，因为像素取自前后两张原图。

超过 1080 行的画面还有 `1080/3` 和 `1080/4`。1080p 下 `all/4` 看起来不比 `720/4` 好；4K 下从 `480/3` 到 `1080/4`，LPIPS 和 `all/4` 相差都在 4% 以内：[docs/quality.zh.md](docs/quality.zh.md)。

## PyTorch

```
git clone https://github.com/playeriv65/RIFE-Next
cd RIFE-Next
pip install torch numpy pillow safetensors
python example/interpolate.py example/first.jpg example/second.jpg middle.png
python example/interpolate.py example/first.jpg example/second.jpg quarter.png --t 0.25 --level 480/3
```

权重就在仓库里（22 MB），整个网络都在 [rife.py](rife.py) 这一个文件里：

```python
from rife import RIFE

net = RIFE.load('weights/rife-4.25-lite-enhanced-20261223.safetensors', 'cuda')
new = net(first, second, t=0.5, level='720/4')  # RGB，[1, 3, H, W]，0 到 1，任意尺寸
```

`t` 是新画面的时刻：0 是第一帧，1 是第二帧。

## ONNX

[Release](https://github.com/playeriv65/RIFE-Next/releases/latest) 里有支持任意尺寸的 `rife-720-4.onnx`、`rife-720-3.onnx`、`rife-480-3.onnx`，和固定尺寸的 `rife-1920x1080-720-4.onnx`，opset 18。输入 `first`、`second`（[1, 3, H, W]，RGB，0 到 1）和 `t`（[1]），输出 `middle`。转换其他档位和尺寸：

```
pip install onnx onnxscript
python tools/to_onnx.py 360/3 rife-360-3.onnx
python tools/to_onnx.py 720/4 rife-2560x1440-720-4.onnx --size 2560x1440
```

## LiteRT

用于 Android，在 GPU 上运行。[Release](https://github.com/playeriv65/RIFE-Next/releases/latest) 里有：

- `rife-any-all-3.tflite`、`rife-any-all-4.tflite`：任意画面尺寸，分别算四个和五个模块，网络看全部行数。
- `rife-1920x1080-720-3.tflite`、`rife-1920x1080-720-4.tflite`：只用于这个尺寸，网络看 720 行。

在 OnePlus 15（骁龙 8 Elite Gen 5）上补一张画面的时间，2026-12-29 测，32 位浮点，全部算子在 GPU 上，不包含画面的拷贝：

| | 四个模块 | 五个模块 |
|---|---:|---:|
| `any`，853x479 | 90 ms | 97 ms |
| `any`，1024x576 | 172 ms | 168 ms |
| `1920x1080`，720 行 | 393 ms | 452 ms |

**任意尺寸。** 文件本身是 1024x576。换尺寸时，在加载之前改掉文件里的一些数字，改哪些由文件末尾的一张表给出。Kotlin 写法：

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

把结果写成文件，再当作模型打开。在上面这台手机上，换一次尺寸约需 2 秒。Python 写法：`python tools/resize_litert.py rife-any-all-3.tflite 853x480 out.tflite`。`resizeInput` 不能用，因为 LiteRT 不知道 `Resampler` 输出的尺寸。

- 输入依次是第一张画面、第二张画面（[1, H, W, 3]，RGB，0 到 1）和时刻（[1, 1, 1, 1]），输出 [1, H, W, 3]。
- **GPU 要设成 32 位浮点**：`setPrecisionLossAllowed(false)`，新接口是精度 FP32。16 位存不下像素的位置，新画面会明显出错。
- 名字带 `-cpu` 的文件给 CPU 用，只有一种尺寸。其他文件用到 `Resampler`，这个算子只有 LiteRT 的 GPU delegate 才有。
- 这些文件没有最后一次光流修正（见下文），因为 delegate 缺少其中两个算子。

转换成其他尺寸，并让网络看更少的行数：

```
pip install litert-torch==0.12.0
python tools/to_litert.py 1280x720 480/3 rife-1280x720-480-3.tflite
```

## 新在哪里

- **可以只算四个模块。** RIFE 针对最后一个模块的画面训练。这里第三、第四个模块的画面在感知损失里和最后一个同样重要，所以算四个模块就能得到好的画面。
- **网络只看亮度。** 新画面的颜色取自原图。
- **全分辨率上的计算更少。** 特征的宽高是画面的一半。最后一个模块只完整读入两张画面，其余每隔一个像素读一个，光流在 1/4 的网格上输出。
- **取像素更清晰。** 用三次 B 样条取像素。换成 RIFE 用的双线性，LPIPS 会高 38%（[测量](https://github.com/playeriv65/rife.cpp/blob/main/docs/levels.md#what-each-part-of-the-engine-is-worth)）。
- **最后再修正一次光流**，在原尺寸画面上用最小二乘法计算，不需要权重。`refine=False` 可以关掉。

## 训练

RIFE 4.25 lite enhanced 从 RIFE 4.25 lite 的权重开始训练了 10 轮，训练更久的模型随后发布。[training](training) 里有代码、提交历史和命令，Release 里的 `flownet.pkl` 带有只在训练时用到的部分，可以接着训练。

## 致谢

RIFE-Next 建立在 Zhewei Huang、Tianyuan Zhang、Wen Heng、Boxin Shi 和 Shuchang Zhou 的 [RIFE](https://arxiv.org/abs/2011.06294) 之上：网络和起始权重来自 [Practical-RIFE](https://github.com/hzwer/Practical-RIFE)，训练代码来自 [ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE)。感谢 hzwer 和所有参与者。

训练数据：[Vimeo90K](http://toflow.csail.mit.edu/)、[ATD-12K](https://github.com/lisiyao21/AnimeInterp) 和 [Adobe240](https://www.cs.ubc.ca/labs/imager/tr/2017/DeepVideoDeblurring/)。

## 许可证

[MIT](LICENSE)。`example` 里的图片也出自 Tears of Steel，出处和许可证同上。
