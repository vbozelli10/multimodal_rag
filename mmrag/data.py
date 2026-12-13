"""Download a Flickr8k split from Hugging Face and unpack it to JPEG files + a captions file."""

from __future__ import annotations

import json
from pathlib import Path

import requests

from mmrag import config

PARQUET_API = "https://huggingface.co/api/datasets/{dataset}/parquet"
CAPTION_COLUMNS = [f"caption_{i}" for i in range(5)]


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {dest.name}: {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def parquet_urls(split: str) -> list[str]:
    r = requests.get(PARQUET_API.format(dataset=config.DATASET_ID), timeout=30)
    r.raise_for_status()
    splits = r.json()["default"]
    if split not in splits:
        raise SystemExit(f"Unknown split {split!r}. Available: {', '.join(splits)}")
    return splits[split]


def load_captions() -> dict[str, list[str]]:
    if not config.CAPTIONS_FILE.is_file():
        return {}
    return json.loads(config.CAPTIONS_FILE.read_text())


def download(split: str = config.DEFAULT_SPLIT, limit: int | None = None) -> int:
    """Fetch `split` (optionally only the first `limit` images). Returns the image count."""
    import pyarrow.parquet as pq

    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    captions: dict[str, list[str]] = {}
    count = 0

    print(f"Downloading Flickr8k '{split}' split from huggingface.co/datasets/{config.DATASET_ID}")
    for shard, url in enumerate(parquet_urls(split)):
        raw = config.RAW_DIR / f"{split}-{shard}.parquet"
        if not raw.exists():
            _download_file(url, raw)
        for batch in pq.ParquetFile(raw).iter_batches(batch_size=128):
            for row in batch.to_pylist():
                image = row["image"]
                name = Path(image.get("path") or f"{split}_{count:05d}.jpg").name
                out = config.IMAGES_DIR / name
                if not out.exists():
                    out.write_bytes(image["bytes"])
                captions[name] = [row[c] for c in CAPTION_COLUMNS if row.get(c)]
                count += 1
                if limit and count >= limit:
                    break
            if limit and count >= limit:
                break
        if limit and count >= limit:
            break

    config.CAPTIONS_FILE.write_text(json.dumps(captions, indent=1))
    print(f"Wrote {count} images to {config.IMAGES_DIR} and captions to {config.CAPTIONS_FILE}")
    return count
