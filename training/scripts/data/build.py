"""Convert the downloaded VFI datasets into the training layout read by the RIFE training code.

Output: $RIFE_TRAIN_ROOT/<dataset>/<seq>/00000.jpg ... and <dataset>/index.jsonl (see docs/data.md).
Usage: uv run python scripts/data/build.py [--only sportsslomo adobe240 ...] [--workers 24] [--limit N]
Re-running resumes: sequences that are already complete are kept, the index is rebuilt from all jobs.
"""

import argparse
import csv
import json
import random
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
import common
from common import frame_size, jpeg_params, need_env, record, seq_ready, write_index, write_sequence

DATASETS = ["atd12k", "sportsslomo", "adobe240", "gopro", "x4k1000fps", "lavib"]


# ---------------------------------------------------------------- workers
def _iter_video(path: str, needed: set[int]):
    """Yield (index, BGR frame) for the needed frame indices, decoding sequentially."""
    cap = cv2.VideoCapture(path)
    last = max(needed)
    i = 0
    while i <= last:
        ok, img = cap.read()
        if not ok:
            break
        if i in needed:
            yield i, img
        i += 1
    cap.release()


def run_windows(job: dict) -> dict:
    """Write the windows of one source (a video, or an ordered list of frame files)."""
    out = Path(job["out"])
    params = job["params"]
    size = job.get("resize")
    recs, written, planned = [], 0, len(job["windows"])
    todo = []
    for seq, idxs in job["windows"]:
        if seq_ready(out, seq, len(idxs)):
            h, w = frame_size(out / seq / "00000.jpg")
            recs.append(record(seq, len(idxs), "jpg", h, w, job["fps"], job["split"]))
        else:
            todo.append((seq, idxs))

    def finish(seq, idxs, imgs):
        nonlocal written
        if size:
            imgs = [cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in imgs]
        write_sequence(out, seq, imgs, params)
        recs.append(
            record(
                seq, len(imgs), "jpg", imgs[0].shape[0], imgs[0].shape[1], job["fps"], job["split"]
            )
        )
        written += 1

    if todo:
        kind, src = job["source"]
        if kind == "files":
            for seq, idxs in todo:
                finish(seq, idxs, [cv2.imread(src[i]) for i in idxs])
        else:
            # Decode sequentially; keep only the frames the pending windows still need (a clip can
            # have thousands of 720p frames).
            todo.sort(key=lambda w: w[1][0])
            pending = deque(todo)
            needed = {i for _, idxs in todo for i in idxs}
            buf: dict[int, object] = {}
            for i, img in _iter_video(src, needed):
                buf[i] = img
                while pending and all(k in buf for k in pending[0][1]):
                    seq, idxs = pending.popleft()
                    finish(seq, idxs, [buf[k] for k in idxs])
                    floor = pending[0][1][0] if pending else None
                    buf = {k: v for k, v in buf.items() if floor is not None and k >= floor}
    return {
        "records": recs,
        "planned": planned,
        "written": written,
        "src": str(job["source"][1])[:80],
    }


def run_copy(job: dict) -> dict:
    """ATD-12K: copy the triplet files unchanged (they are already 1280x720 JPEG)."""
    out = Path(job["out"])
    seq = job["seq"]
    if not seq_ready(out, seq, 3):
        tmp = out / (seq + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for i, f in enumerate(job["files"]):
            shutil.copyfile(f, tmp / f"{i:05d}.jpg")
        shutil.rmtree(out / seq, ignore_errors=True)
        tmp.rename(out / seq)
    h, w = frame_size(out / seq / "00000.jpg")
    return {
        "records": [record(seq, 3, "jpg", h, w, None, job["split"])],
        "planned": 1,
        "written": 1,
        "src": seq,
    }


# ---------------------------------------------------------------- planners
def video_frame_counts(paths: list[Path]) -> dict[Path, int]:
    """Number of frames each video decodes to (the container header can overstate it by ~10)."""

    def count(p: Path) -> int:
        cap = cv2.VideoCapture(str(p))
        n = 0
        while cap.grab():
            n += 1
        cap.release()
        return n

    with ThreadPool(24) as pool:
        return dict(zip(paths, pool.map(count, paths, chunksize=4), strict=True))


def author_window_starts(n: int, window: int) -> list[int]:
    """The author's windows of one clip: range(0, n - window, window)."""
    return list(range(0, n - window, window))


def plan_atd12k(cfg, roots, out, params, rng):
    c = cfg["atd12k"]
    src = roots["eval"] / c["src"]
    names = sorted(p.name for p in src.iterdir() if p.is_dir())
    test = {n for d in c["test_dirs"] for n in (p.name for p in (roots["eval"] / d).iterdir())}
    clash = test & set(names)
    if clash:
        raise SystemExit(
            f"atd12k: {len(clash)} train names also in test dirs, e.g. {sorted(clash)[:3]}"
        )
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(re.sub(r"_\d+(_s\d+)?$", "", n), []).append(n)
    small = sorted(g for g, v in groups.items() if len(v) <= c["val_target"])
    rng.shuffle(small)
    val, tot = set(), 0
    for g in small:
        if tot >= c["val_target"] * 0.75:
            break
        val.add(g)
        tot += len(groups[g])
    jobs = []
    for g, v in groups.items():
        for n in v:
            jobs.append(
                {
                    "kind": "copy",
                    "out": str(out),
                    "seq": n,
                    "split": "val" if g in val else "train",
                    "files": [str(src / n / f) for f in c["frame_names"]],
                }
            )
    return jobs, {"excluded": {}, "val_groups": sorted(val)}


def read_list(path: Path) -> dict[str, list[int]]:
    d: dict[str, list[int]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            clip, fr = line.split("/")
            d.setdefault(clip, []).append(int(re.findall(r"\d+", fr)[0]))
    return {k: sorted(v) for k, v in d.items()}


def windows_in_runs(frames: list[int], win: int) -> list[int]:
    """Start frames of non-overlapping `win`-frame windows inside the contiguous runs of `frames`."""
    starts, run_start = [], frames[0]
    runs, prev = [], frames[0]
    for f in frames[1:]:
        if f != prev + 1:
            runs.append((run_start, prev))
            run_start = f
        prev = f
    runs.append((run_start, prev))
    for a, b in runs:
        s = a
        while s + win - 1 <= b:
            starts.append(s)
            s += win
    return starts


def evenly(items: list, k: int) -> list:
    if len(items) <= k:
        return items
    return (
        [items[round(i * (len(items) - 1) / (k - 1))] for i in range(k)]
        if k > 1
        else [items[len(items) // 2]]
    )


def plan_sportsslomo(cfg, roots, out, params, rng):
    c = cfg["sportsslomo"]
    src = roots["src"]
    tr, te = read_list(src / c["train_list"]), read_list(src / c["test_list"])
    shared = sorted(set(tr) & set(te))
    clips = sorted(set(tr) - set(shared))
    val = set(rng.sample(clips, c["val_clips"]))
    path = {clip: src / c["videos"] / f"{clip}.mp4" for clip in clips}
    counts = video_frame_counts([path[clip] for clip in clips if clip not in val])
    jobs = []
    for clip in clips:
        if clip in val:
            split = "val"
            starts = evenly(windows_in_runs(tr[clip], c["window"]), c["val_windows_per_clip"])
        else:
            split = "train"
            starts = author_window_starts(counts[path[clip]], c["window"])
        if not starts:
            continue
        jobs.append(
            {
                "kind": "windows",
                "out": str(out),
                "params": params,
                "fps": 30.0,
                "split": split,
                "source": ("video", str(path[clip])),
                "windows": [(f"{clip}_f{s:04d}", list(range(s, s + c["window"]))) for s in starts],
            }
        )
    return jobs, {
        "excluded": {"clips_in_both_lists": shared},
        "val_clips": len(val),
        "train_clips": len(counts),
        "train_video_frames": sum(counts.values()),
    }


def plan_adobe240(cfg, roots, out, params, rng):
    c = cfg["adobe240"]
    src = roots["src"]
    vd = src / c["videos"]
    on_disk = {p.stem: p.name for p in vd.iterdir() if not p.name.startswith(".")}
    listed = [l.strip() for l in (common.CONFIG_PATH.parent / c["train_list"]).read_text().splitlines()]
    listed = [l for l in listed if l]
    test = [l.strip() for l in (src / c["test_list"]).read_text().splitlines() if l.strip()]
    test_stems = {Path(t).stem for t in test}
    missing = [v for v in listed if v not in on_disk]
    if missing:
        raise SystemExit(f"adobe240: listed train videos missing: {missing[:3]}")
    shared = sorted(set(listed) & test_stems)
    train = sorted(set(listed) - test_stems)
    unlisted = sorted(set(on_disk) - set(listed) - test_stems)
    val = set(rng.sample(train, c["val_videos"]))
    counts = video_frame_counts([vd / on_disk[v] for v in train])
    jobs = []
    for v in train:
        starts = author_window_starts(counts[vd / on_disk[v]], c["window"])
        jobs.append(
            {
                "kind": "windows",
                "out": str(out),
                "params": params,
                "fps": c["fps"],
                "split": "val" if v in val else "train",
                "source": ("video", str(vd / on_disk[v])),
                "windows": [(f"{v}_f{s:05d}", list(range(s, s + c["window"]))) for s in starts],
            }
        )
    return jobs, {
        "excluded": {
            "videos_not_in_either_list": unlisted,
            "author_train_videos_in_test_list": shared,
            "test_videos": test,
        },
        "val_videos": sorted(val),
        "train_videos": len(counts),
        "train_video_frames": sum(counts.values()),
    }


def plan_gopro(cfg, roots, out, params, rng):
    c = cfg["gopro"]
    root = roots["src"] / c["root"]
    train = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    test = sorted(p.name for p in (root / "test").iterdir() if p.is_dir())
    assert not set(train) & set(test), "gopro train/test dirs overlap"
    val = set(rng.sample(train, c["val_seqs"]))
    jobs = []
    for s in train:
        files = sorted(str(p) for p in (root / "train" / s).glob("*.png"))
        starts = author_window_starts(len(files), c["span"])
        k = c["span"] // c["stride"]
        jobs.append(
            {
                "kind": "windows",
                "out": str(out),
                "params": params,
                "fps": 240.0 / c["stride"],
                "split": "val" if s in val else "train",
                "source": ("files", files),
                "windows": [
                    (f"{s}_f{a:05d}", [a + c["stride"] * j for j in range(k)]) for a in starts
                ],
            }
        )
    return jobs, {"excluded": {"test_sequences": test}, "val_seqs": sorted(val)}


def plan_x4k1000fps(cfg, roots, out, params, rng):
    c = cfg["x4k1000fps"]
    root = roots["src"] / c["root"]
    held = set()  # scene ids that appear in X-TEST / val clip names (TESTnn_<scene>_f<start>)
    for d in ("test", "val"):
        for p in (root / d).glob("Type*/*"):
            held.add(p.name.split("_")[1])
    scenes = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    dropped = sorted(set(scenes) & held)
    scenes = [s for s in scenes if s not in held]
    val = set(rng.sample(scenes, c["val_scenes"]))
    idx = list(range(0, 65, c["stride"]))
    jobs = []
    for s in scenes:
        clips = sorted(p.name for p in (root / "train" / s).iterdir() if p.is_dir())[
            :: c["keep_every_nth_clip"]
        ]
        for clip in clips:
            files = [str(root / "train" / s / clip / f"{i:04d}.png") for i in range(65)]
            jobs.append(
                {
                    "kind": "windows",
                    "out": str(out),
                    "params": params,
                    "fps": 1000.0 / c["stride"],
                    "split": "val" if s in val else "train",
                    "source": ("files", files),
                    "windows": [(f"{s}_{clip}", idx)],
                }
            )
    return jobs, {
        "excluded": {"train_scenes_shared_with_xtest_ids": dropped},
        "val_scenes": sorted(val),
    }


def plan_lavib(cfg, roots, out, params, rng):
    c = cfg["lavib"]
    root = roots["src"] / c["root"]
    ann = root / "annotations"

    def rows(f):
        with open(ann / f) as fh:
            return list(csv.reader(fh))[1:]

    test_names = {r[0] for f in ann.glob("test*.csv") for r in rows(f.name)}
    train = [r for r in rows("train.csv") if r[0] not in test_names]
    val = [r for r in rows("val.csv") if r[0] not in test_names]
    dropped = sum(1 for r in rows("train.csv") if r[0] in test_names)
    jobs = []
    for split, pool, k in (("train", train, c["train_clips"]), ("val", val, c["val_clips"])):
        for r in rng.sample(sorted(pool), k):
            name = "{}_shot{}_{}_{}_{}".format(*r)
            s = rng.randint(0, 60 - c["window"])
            jobs.append(
                {
                    "kind": "windows",
                    "out": str(out),
                    "params": params,
                    "fps": 60.0,
                    "split": split,
                    "resize": c["size"],
                    "source": ("video", str(root / "data/LAVIB/segments" / name / "vid.mp4")),
                    "windows": [(f"{name}_f{s:02d}", list(range(s, s + c["window"])))],
                }
            )
    return jobs, {"excluded": {"train_rows_with_name_in_test_csv": dropped}}


PLANNERS = {
    "atd12k": plan_atd12k,
    "sportsslomo": plan_sportsslomo,
    "adobe240": plan_adobe240,
    "gopro": plan_gopro,
    "x4k1000fps": plan_x4k1000fps,
    "lavib": plan_lavib,
}


# ---------------------------------------------------------------- driver
def dispatch(job):
    return run_copy(job) if job["kind"] == "copy" else run_windows(job)


def build(
    name: str, cfg: dict, roots: dict, train_root: Path, workers: int, limit: int | None
) -> None:
    out = train_root / name
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{cfg['common']['seed']}-{name}")
    params = jpeg_params(cfg, chroma_444=cfg.get(name, {}).get("chroma_444", False))
    jobs, info = PLANNERS[name](cfg, roots, out, params, rng)
    if limit:
        jobs = jobs[:limit]
    t0 = time.time()
    recs, planned, written = [], 0, 0
    print(f"[{name}] {len(jobs)} jobs, {workers} workers, out={out}", flush=True)
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(dispatch, jobs, chunksize=1), 1):
            recs += r["records"]
            planned += r["planned"]
            written += r["written"]
            if i % max(1, len(jobs) // 40) == 0 or i == len(jobs):
                print(
                    f"[{name}] {i}/{len(jobs)} jobs  seq={len(recs)}  {time.time() - t0:.0f}s",
                    flush=True,
                )
    keep = {r["seq"] for r in recs}
    for d in out.iterdir():  # leftovers of an older plan or an interrupted run
        if d.is_dir() and d.name not in keep and not limit:
            shutil.rmtree(d)
    write_index(out, recs)
    commit = subprocess.run(
        ["git", "-C", str(common.REPO), "rev-parse", "--short", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    meta = {
        "dataset": name,
        "config": cfg[name],
        "common": cfg["common"],
        "sequences": len(recs),
        "frames": sum(r["n"] for r in recs),
        "planned_windows": planned,
        "wall_s": round(time.time() - t0),
        "commit": commit,
        "info": info,
    }
    (out / "build.json").write_text(json.dumps(meta, indent=1))
    dropped = planned - len(recs)
    print(
        f"[{name}] done: {len(recs)} sequences, {meta['frames']} frames, {dropped} windows dropped "
        f"(incomplete decode), {meta['wall_s']}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument(
        "--limit",
        type=int,
        help="process only the first N jobs (smoke test; index covers those only)",
    )
    ap.add_argument("--out", type=Path, help="override RIFE_TRAIN_ROOT")
    a = ap.parse_args()
    if a.workers > 32:
        raise SystemExit("--workers must be <= 32 (shared host)")
    cfg = common.load_config()
    roots = {"src": need_env("RIFE_SRC_ROOT"), "eval": need_env("RIFE_EVAL_ROOT")}
    train_root = a.out or need_env("RIFE_TRAIN_ROOT")
    for name in a.only:
        build(name, cfg, roots, train_root, a.workers, a.limit)


if __name__ == "__main__":
    main()
