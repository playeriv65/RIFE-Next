# Quality

[中文](quality.zh.md)

LPIPS and FloLPIPS measure visible errors of a new frame against the one that was filmed; lower is better. The columns of the levels give the difference to RIFE 4.25 lite in percent, with the standard error of the paired difference; − is better. Names of the levels: [README](../README.md#levels).

RIFE 4.25 lite runs with its author's code and weights in PyTorch, fp32, with bilinear sampling, scale 1. RIFE 4.25 lite enhanced (the columns of the levels) runs with [rife.py](../rife.py) and the weights of this repository, fp32. Same pairs, same measuring code, 2026-12-29.

## 1080p

4237 pairs, half of them 1920x1080, the others from 768x768 to 2048x1080. LPIPS, last row FloLPIPS:

| set | pairs | RIFE 4.25 lite | `all/4` | `720/4` | `720/3` | `480/3` | `360/3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| camera videos, 30 to 60 fps | 1000 | 0.0298 | −12.8 ± 0.5 | −12.1 ± 0.7 | −10.1 ± 0.7 | −7.7 ± 0.7 | −5.5 ± 0.7 |
| camera videos, 24 to 60 fps | 1000 | 0.0403 | −6.0 ± 0.3 | −6.1 ± 0.3 | −4.5 ± 0.3 | −3.4 ± 0.4 | −3.8 ± 0.4 |
| films, 30 to 60 fps | 459 | 0.0621 | −7.0 ± 0.5 | −5.8 ± 0.6 | −5.4 ± 0.5 | −4.7 ± 0.7 | −3.2 ± 0.8 |
| animation | 1000 | 0.0404 | −4.8 ± 0.4 | −5.5 ± 0.5 | −4.3 ± 0.5 | −1.9 ± 0.5 | +1.0 ± 0.5 |
| videos with subtitles and comments | 420 | 0.0479 | −6.9 ± 0.6 | −6.4 ± 0.7 | −5.3 ± 0.6 | −2.7 ± 0.8 | −0.2 ± 1.1 |
| signs and print in the scene | 60 | 0.0358 | −9.4 ± 1.2 | −8.1 ± 1.3 | −6.6 ± 1.3 | −3.9 ± 1.6 | −1.8 ± 2.2 |
| DAVIS, fast motion | 90 | 0.1238 | −7.0 ± 0.9 | −9.9 ± 1.4 | −9.4 ± 1.3 | −9.7 ± 1.9 | −9.0 ± 2.0 |
| UVG, 60 to 120 fps | 112 | 0.0536 | −7.8 ± 2.0 | −1.5 ± 3.0 | −0.3 ± 3.6 | +3.9 ± 3.3 | +6.1 ± 3.4 |
| Inter4K at 1080p | 96 | 0.0246 | −14.0 ± 1.9 | −12.5 ± 1.7 | −10.8 ± 1.6 | −8.7 ± 1.6 | −6.1 ± 1.8 |
| **all** | 4237 | 0.0426 | −7.4 ± 0.2 | −7.1 ± 0.2 | −5.9 ± 0.2 | −4.1 ± 0.3 | −2.5 ± 0.3 |
| all, FloLPIPS | 4237 | 0.0858 | −4.8 ± 0.3 | −5.6 ± 0.3 | −5.0 ± 0.3 | −3.1 ± 0.4 | −0.8 ± 0.4 |

- The default `720/4` is better than the original in the mean of every set; in UVG the difference is within the error.
- `360/3` is worse than the original on animation and in UVG, `480/3` in UVG; there `720/3` is equal to it. UVG has slow motion.
- Of the pairs in which the two differ most, `720/4` is better where things move far between two frames. It is worse on repeating lines, such as a wall of narrow boards, on letters that turn quickly, and on subtitles that vanish or stand over fast motion.

## 4K

1000 pairs from films and Inter4K, same method. The author recommends scale 0.5 for 4K, so both are here; the differences are to scale 1:

| | LPIPS | % | FloLPIPS | % |
|---|---:|---:|---:|---:|
| RIFE 4.25 lite, scale 1 | 0.0536 | | 0.0885 | |
| RIFE 4.25 lite, scale 0.5 | 0.0619 | +15.5 ± 0.9 | 0.0942 | +6.5 ± 1.1 |
| `all/4` | 0.0500 | −6.7 ± 0.3 | 0.0832 | −6.0 ± 0.5 |
| `1080/4` | 0.0501 | −6.4 ± 0.3 | 0.0811 | −8.3 ± 0.9 |
| `1080/3` | 0.0505 | −5.7 ± 0.3 | 0.0816 | −7.8 ± 0.9 |
| `720/4` | 0.0507 | −5.3 ± 0.4 | 0.0814 | −7.9 ± 0.8 |
| `720/3` | 0.0510 | −4.9 ± 0.4 | 0.0821 | −7.2 ± 0.8 |
| `480/3` | 0.0518 | −3.3 ± 0.4 | 0.0838 | −5.3 ± 0.9 |
| `360/3` | 0.0530 | −1.1 ± 0.5 | 0.0870 | −1.6 ± 1.0 |

- Every level is better than the original at scale 1. Against scale 0.5, `720/4` is 18% better in LPIPS.
