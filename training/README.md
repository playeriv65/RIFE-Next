# Training

The code that made RIFE 4.25 lite enhanced, with its history: it began as the training code of [ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE), then took over network and losses of the training code
that the author published for RIFE 4.25 (linked in [Practical-RIFE](https://github.com/hzwer/Practical-RIFE), "Model training"), and was changed from there. The commits are those of a larger private repository, reduced to these files; messages sometimes name files that are not here.

```
uv sync                       # Python 3.12, PyTorch 2.13
cp .env.example .env          # folders of data and runs
```

**Data.** `dataset.py` reads `<dataset>/index.jsonl` with the frames beside it. Two scripts index Vimeo90K where it lies, one converts the other datasets:

```
python scripts/make_vimeo_index.py --help                       triplets, for validation
python scripts/make_vimeo_septuplet_index.py --help             septuplets, without those that share a frame with the test set
python scripts/data/build.py --only atd12k adobe240             reads RIFE_SRC_ROOT and RIFE_EVAL_ROOT, scripts/data/config.toml
```

**Start weights** from the `flownet.pkl` of [RIFE 4.25.lite](https://github.com/hzwer/Practical-RIFE): colour filters are added up to filters for brightness, and layers that work on a coarser grid are computed from the old ones.

```
python scripts/fold_luma.py train_log/flownet.pkl start.pkl
```

**The run**: 2 GPUs, 10 epochs, 113360 steps with 4 crops of 384 x 384 per GPU, each also mirrored left to right, peak learning rate 5e-5.

```
GPUS=0,1 RUN_NAME=lite scripts/train.sh --config configs/train.toml --init_weights start.pkl
python ../tools/from_training.py runs/lite/flownet.pkl ../weights/mine.safetensors
```

`--trainer standard` runs on GPUs without fp16 tensor cores. The same command continues a run that was stopped.

**What it learns from.** All constants are in `configs`, each file on top of the one that it names as `base`. The losses are the author's: L1 and features of the network's own encoder for every block, two teachers of which one sees the true frame,
VGG19 features with their Gram matrices, SSIM. VGG also looks at the frames after blocks 2 and 3, with the weight of the last one. Validation prints the losses, PSNR and LPIPS for these blocks too.

`python -m pytest tests` checks among others that a stopped and continued run gives the weights of an uninterrupted one.
