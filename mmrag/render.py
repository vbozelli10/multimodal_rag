"""Terminal output and a PNG contact sheet of the ranked results."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from mmrag import config
from mmrag.index import Hit

THUMB = 240
PAD = 10
LABEL_H = 28
TITLE_H = 40


def print_hits(query: str, hits: list[Hit]) -> None:
    width = shutil.get_terminal_size((120, 20)).columns
    print(f'\nTop {len(hits)} for: "{query}"\n')
    print(f"{'#':>2}  {'score':>6}  {'image':<27}  dataset caption (for reference)")
    print(f"{'-' * 2}  {'-' * 6}  {'-' * 27}  {'-' * 31}")
    cap_w = max(20, width - 43)
    for h in hits:
        cap = h.caption if len(h.caption) <= cap_w else h.caption[:cap_w - 1] + "…"
        print(f"{h.rank:>2}  {h.score:6.3f}  {h.file:<27}  {cap}")


def slug(text: str, max_len: int = 60) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:max_len] or "query"


def contact_sheet(query: str, hits: list[Hit], out: Path | None = None, cols: int = 5) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    rows = -(-len(hits) // cols)
    ncols = min(cols, len(hits))
    W = PAD + ncols * (THUMB + PAD)
    H = TITLE_H + rows * (THUMB + LABEL_H + PAD) + PAD
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    title_font = ImageFont.load_default(size=20)
    label_font = ImageFont.load_default(size=15)
    draw.text((PAD, 10), f'"{query}"', fill="black", font=title_font)

    for i, h in enumerate(hits):
        r, c = divmod(i, cols)
        x = PAD + c * (THUMB + PAD)
        y = TITLE_H + r * (THUMB + LABEL_H + PAD)
        img = Image.open(h.path).convert("RGB")
        img.thumbnail((THUMB, THUMB))
        sheet.paste(img, (x + (THUMB - img.width) // 2, y + (THUMB - img.height) // 2))
        draw.text((x, y + THUMB + 5), f"#{h.rank}  score {h.score:.3f}", fill="black", font=label_font)

    out = out or config.RESULTS_DIR / f"{slug(query)}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out
