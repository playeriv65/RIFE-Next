"""Validate a converted training set: index vs directories, frame files and sizes, decode checks,
train/val separation and absence of test-list sequences.
Usage: uv run python scripts/data/validate.py [--only gopro ...] [--decode 12]
"""

import argparse
import csv
import itertools
import json
import random
import re
import sys
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common
from build import DATASETS, read_list
from common import frame_size, need_env


def source_key(ds: str, seq: str) -> str:
    """Identifier of the source clip/video/scene a sequence was cut from."""
    if ds == "sportsslomo":
        return seq.split("_f")[0]
    if ds in ("adobe240", "gopro"):
        return re.sub(r"_f\d+$", "", seq)
    if ds == "x4k1000fps":
        return seq.split("_")[0]
    if ds == "lavib":
        return seq.split("_")[0]
    if ds == "atd12k":
        return re.sub(r"_\d+(_s\d+)?$", "", seq)
    raise KeyError(ds)


def test_keys(ds: str, cfg: dict, src: Path, ev: Path) -> set[str]:
    c = cfg[ds]
    if ds == "sportsslomo":
        return set(read_list(src / c["test_list"]))
    if ds == "adobe240":
        return {
            Path(l.strip()).stem
            for l in (src / c["test_list"]).read_text().splitlines()
            if l.strip()
        }
    if ds == "gopro":
        return {p.name for p in (src / c["root"] / "test").iterdir()}
    if ds == "x4k1000fps":
        return {
            p.name.split("_")[1]
            for d in ("test", "val")
            for p in (src / c["root"] / d).glob("Type*/*")
        }
    if ds == "lavib":
        return {
            r[0]
            for f in (src / c["root"] / "annotations").glob("test*.csv")
            for r in list(csv.reader(open(f)))[1:]
        }
    if ds == "atd12k":
        return {p.name for d in c["test_dirs"] for p in (ev / d).iterdir()}
    raise KeyError(ds)


def check(
    ds: str, root: Path, cfg: dict, src: Path, ev: Path, n_decode: int, rng: random.Random
) -> list[str]:
    errs = []
    d = root / ds
    recs = [json.loads(line) for line in (d / "index.jsonl").read_text().splitlines()]
    dirs = {p.name for p in d.iterdir() if p.is_dir()}
    seqs = [r["seq"] for r in recs]
    if len(set(seqs)) != len(seqs):
        errs.append("duplicate seq in index")
    if set(seqs) != dirs:
        errs.append(
            f"index/dirs differ: {len(set(seqs) - dirs)} missing dirs, {len(dirs - set(seqs))} unindexed dirs"
        )
    keys = {"seq", "n", "ext", "h", "w", "fps", "split"}

    def check_record(r: dict) -> str | None:
        if set(r) != keys or r["split"] not in ("train", "val") or r["ext"] not in ("jpg", "png"):
            return f"bad record {r}"
        files = sorted(p.name for p in (d / r["seq"]).iterdir())
        if files != [f"{i:05d}.{r['ext']}" for i in range(r["n"])]:
            return f"{r['seq']}: frame files {files[:3]}.. != n={r['n']}"
        for i in (0, r["n"] - 1):
            if frame_size(d / r["seq"] / files[i]) != (r["h"], r["w"]):
                return f"{r['seq']}: frame {i} size differs from index"
        return None

    with ThreadPool(32) as pool:  # network disk: latency bound, not CPU bound
        errs += [e for e in pool.map(check_record, recs, chunksize=64) if e]
    by = {"train": set(), "val": set()}
    for r in recs:
        by[r["split"]].add(source_key(ds, r["seq"]))
    if by["train"] & by["val"]:
        errs.append(f"train/val share {len(by['train'] & by['val'])} source keys")
    tk = test_keys(ds, cfg, src, ev) if src else set()
    leak = (by["train"] | by["val"]) & tk
    if leak:
        errs.append(f"{len(leak)} source keys in test lists: {sorted(leak)[:3]}")
    stats = []
    for r in rng.sample(recs, min(n_decode, len(recs))):
        imgs = [cv2.imread(str(d / r["seq"] / f"{i:05d}.{r['ext']}")) for i in range(r["n"])]
        if any(im is None or im.shape[:2] != (r["h"], r["w"]) for im in imgs):
            errs.append(f"{r['seq']}: decode/size failure")
            continue
        m = [float(im.mean()) for im in imgs]
        adj = [float(np.abs(a.astype(np.int16) - b).mean()) for a, b in itertools.pairwise(imgs)]
        if not (3 < min(m) and max(m) < 252) or (adj and max(adj) == 0):
            errs.append(f"{r['seq']}: suspicious frames mean={m} adjacent diff={adj}")
        stats.append(
            (
                r["seq"],
                r["n"],
                f"{r['w']}x{r['h']}",
                round(np.mean(m), 1),
                round(float(np.mean(adj)) if adj else 0, 2),
            )
        )
    n_tr = sum(r["split"] == "train" for r in recs)
    print(
        f"[{ds}] sequences={len(recs)} (train {n_tr}, val {len(recs) - n_tr}) frames={sum(r['n'] for r in recs)} "
        f"source keys train={len(by['train'])} val={len(by['val'])} test-list keys checked={len(tk)}"
    )
    for s in stats[:4]:
        print("    decoded", s)
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--decode", type=int, default=12)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--no-test-lists",
        action="store_true",
        help="skip the test-list check (host without the sources)",
    )
    a = ap.parse_args()
    cfg = common.load_config()
    root = a.out or need_env("RIFE_TRAIN_ROOT")
    src, ev = (
        (None, None) if a.no_test_lists else (need_env("RIFE_SRC_ROOT"), need_env("RIFE_EVAL_ROOT"))
    )
    bad = 0
    for ds in a.only:
        errs = check(ds, root, cfg, src, ev, a.decode, random.Random(0))
        for e in errs[:10]:
            print(f"  ERROR {ds}: {e}")
        bad += len(errs)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
