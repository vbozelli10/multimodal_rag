"""Paths and settings. Every setting can be overridden with an environment variable
(or a line in a `.env` file at the project root)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("MMRAG_HOME", Path(__file__).resolve().parent.parent))


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines, no override of variables already set."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


_load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.environ.get("MMRAG_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
IMAGES_DIR = DATA_DIR / "images"
CAPTIONS_FILE = DATA_DIR / "captions.json"
INDEX_DIR = DATA_DIR / "index"
RESULTS_DIR = Path(os.environ.get("MMRAG_RESULTS_DIR", ROOT / "results"))

# Flickr8k mirrored on Hugging Face as parquet (image bytes + 5 captions per image).
# Splits: train (6000 images), validation (1000), test (1000).
DATASET_ID = os.environ.get("MMRAG_DATASET", "jxie/flickr8k")
DEFAULT_SPLIT = os.environ.get("MMRAG_SPLIT", "test")

# CLIP: ViT-B/32 trained on LAION-2B. Small (~150M params), runs fine on CPU.
CLIP_MODEL = os.environ.get("CLIP_MODEL", "ViT-B-32")
CLIP_PRETRAINED = os.environ.get("CLIP_PRETRAINED", "laion2b_s34b_b79k")

# Gemini: newest stable Flash model at the time of writing. If Google retires it,
# the 404 error lists the models your key can use; set GEMINI_MODEL to one of them.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
