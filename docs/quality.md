# Quality of the levels

Measurements of [rife.cpp](https://github.com/playeriv65/rife.cpp/blob/main/docs/levels.md) with the weights of 2026-12-23. LPIPS and FloLPIPS measure visible errors; lower is better. Names of the levels: [README](../README.md#levels).

**1080p**: over 4237 pairs of frames `all/4` and `720/4` have the same mean LPIPS, 0.0399.

**4K**: 1000 frames from films and Inter4K, 2026-12-25. Difference to `all/4` in percent, with the standard error; + is worse:

| level | lines, blocks | LPIPS | FloLPIPS |
|---|---|---:|---:|
| `480/3` | 480 lines, 4 blocks | +3.0 ± 0.5 | -0.4 ± 0.9 |
| `720/3` | 720 lines, 4 blocks | +1.3 ± 0.4 | -2.4 ± 0.8 |
| `720/4` | 720 lines, 5 blocks | +0.7 ± 0.5 | -3.3 ± 0.8 |
| `1080/3` | 1080 lines, 4 blocks | +0.3 ± 0.3 | -3.1 ± 0.9 |
| `1080/4` | 1080 lines, 5 blocks | -0.4 ± 0.3 | -3.7 ± 0.9 |
