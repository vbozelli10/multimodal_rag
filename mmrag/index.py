"""A flat vector index: one .npy matrix of image embeddings plus a JSON manifest.
At Flickr8k scale (≤8k vectors) exact search with numpy takes about a millisecond,
so a vector database would add infrastructure without adding anything."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mmrag import config
from mmrag.data import load_captions
from mmrag.embed import Clip

EMBEDDINGS_FILE = config.INDEX_DIR / "embeddings.npy"
MANIFEST_FILE = config.INDEX_DIR / "manifest.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class Hit:
    rank: int
    file: str
    score: float
    caption: str

    @property
    def path(self) -> Path:
        return config.IMAGES_DIR / self.file


@dataclass
class Index:
    embeddings: np.ndarray  # (N, D), rows L2-normalised
    files: list[str]
    model: str
    pretrained: str

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        scores = self.embeddings @ query_vec
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.files[i], float(scores[i])) for i in top]


def build(clip: Clip, batch_size: int = 32) -> Index:
    # Index exactly what the last download produced (captions.json), so a re-download with
    # --limit shrinks the index even though older images are still on disk.
    files = sorted(f for f in load_captions() if (config.IMAGES_DIR / f).is_file())
    if not files and config.IMAGES_DIR.is_dir():
        files = sorted(p.name for p in config.IMAGES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise SystemExit(f"No images in {config.IMAGES_DIR}. Run `python -m mmrag download` first.")
    print(f"Embedding {len(files)} images with {clip.model_name}/{clip.pretrained} on {clip.device}")
    t0 = time.time()
    emb = clip.embed_images([config.IMAGES_DIR / f for f in files], batch_size=batch_size)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_FILE, emb.astype(np.float32))
    MANIFEST_FILE.write_text(json.dumps({
        "model": clip.model_name, "pretrained": clip.pretrained,
        "dim": int(emb.shape[1]), "count": len(files), "files": files,
    }, indent=1))
    print(f"Index saved to {config.INDEX_DIR} ({len(files)} x {emb.shape[1]}, {time.time() - t0:.1f}s)")
    return Index(emb, files, clip.model_name, clip.pretrained)


def load() -> Index:
    if not (EMBEDDINGS_FILE.is_file() and MANIFEST_FILE.is_file()):
        raise SystemExit("No index found. Run `python -m mmrag index` first.")
    m = json.loads(MANIFEST_FILE.read_text())
    if (m["model"], m["pretrained"]) != (config.CLIP_MODEL, config.CLIP_PRETRAINED):
        raise SystemExit(
            f"Index was built with {m['model']}/{m['pretrained']} but the configured model is "
            f"{config.CLIP_MODEL}/{config.CLIP_PRETRAINED}. Re-run `python -m mmrag index`."
        )
    return Index(np.load(EMBEDDINGS_FILE), m["files"], m["model"], m["pretrained"])


class Retriever:
    """Index + CLIP text encoder + captions (captions are only used for display/eval)."""

    def __init__(self, clip: Clip | None = None, index: Index | None = None):
        self.index = index or load()
        self.clip = clip or Clip()
        self.captions = load_captions()

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.clip.embed_texts([query])[0]
        return [
            Hit(rank=r, file=f, score=s, caption=(self.captions.get(f) or [""])[0])
            for r, (f, s) in enumerate(self.index.search(q, k), start=1)
        ]
