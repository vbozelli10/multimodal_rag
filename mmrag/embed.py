"""CLIP wrapper: images and text go into the same L2-normalised embedding space,
so cosine similarity is a plain dot product."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from mmrag import config


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Clip:
    def __init__(self, model_name: str = config.CLIP_MODEL, pretrained: str = config.CLIP_PRETRAINED,
                 device: str | None = None):
        import open_clip

        self.model_name, self.pretrained = model_name, pretrained
        self.device = device or pick_device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def embed_texts(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                tokens = self.tokenizer(texts[i:i + batch_size]).to(self.device)
                feats = self.model.encode_text(tokens)
                out.append(torch.nn.functional.normalize(feats, dim=-1).float().cpu().numpy())
        return np.concatenate(out)

    def embed_images(self, paths: list[Path], batch_size: int = 32) -> np.ndarray:
        import torch
        from PIL import Image

        out = []
        with torch.no_grad():
            for i in range(0, len(paths), batch_size):
                batch = [self.preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]]
                feats = self.model.encode_image(torch.stack(batch).to(self.device))
                out.append(torch.nn.functional.normalize(feats, dim=-1).float().cpu().numpy())
                done = min(i + batch_size, len(paths))
                print(f"\r  embedded {done}/{len(paths)} images", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
        return np.concatenate(out)
