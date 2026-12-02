"""Shared helpers for the training-data conversion: env loading, JPEG writing, index writing."""

import json
import os
import shutil
from pathlib import Path

import cv2

try:
    import tomllib
except ImportError:  # pragma: no cover
    raise SystemExit("Python >= 3.11 required")

cv2.setNumThreads(1)
REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).with_name("config.toml")


def load_env() -> None:
    """Fill os.environ from <repo>/.env without overriding variables that are already set."""
    path = REPO / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def need_env(name: str) -> Path:
    load_env()
    if name not in os.environ:
        raise SystemExit(f"{name} is not set (environment or {REPO / '.env'})")
    return Path(os.environ[name])


def load_config() -> dict:
    with open(CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


def jpeg_params(cfg: dict, chroma_444: bool = False) -> list[int]:
    c = cfg["common"]
    p = [
        cv2.IMWRITE_JPEG_QUALITY,
        c["jpeg_quality"],
        cv2.IMWRITE_JPEG_OPTIMIZE,
        int(c["jpeg_optimize"]),
    ]
    if chroma_444:
        p += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    return p


def write_sequence(out_dir: Path, seq: str, frames, params: list[int]) -> None:
    """Write BGR frames as <out_dir>/<seq>/00000.jpg ...; atomic via a temp dir + rename."""
    final = out_dir / seq
    tmp = out_dir / (seq + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for i, img in enumerate(frames):
        if not cv2.imwrite(str(tmp / f"{i:05d}.jpg"), img, params):
            raise RuntimeError(f"imwrite failed: {tmp}/{i:05d}.jpg")
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)


def seq_ready(out_dir: Path, seq: str, n: int, ext: str = "jpg") -> bool:
    d = out_dir / seq
    return (
        d.is_dir()
        and all((d / f"{i:05d}.{ext}").exists() for i in range(n))
        and not (d / f"{n:05d}.{ext}").exists()
    )


def frame_size(path: Path) -> tuple[int, int]:
    """(h, w) of an image file, read from the header only."""
    from PIL import Image

    with Image.open(path) as im:
        return im.height, im.width


def record(seq, n, ext, h, w, fps, split) -> dict:
    return {"seq": seq, "n": n, "ext": ext, "h": h, "w": w, "fps": fps, "split": split}


def write_index(ds_dir: Path, records: list[dict]) -> None:
    records = sorted(records, key=lambda r: r["seq"])
    tmp = ds_dir / "index.jsonl.tmp"
    with open(tmp, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    tmp.rename(ds_dir / "index.jsonl")
