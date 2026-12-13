"""Command-line interface.

    python -m mmrag index                       # download Flickr8k (test split) + embed images
    python -m mmrag search "a dog on the beach" # ranked top-k images
    python -m mmrag ask 1 "What breed is it?"   # ask Gemini about result #1 of the last search
    python -m mmrag eval                        # recall@k using the dataset captions as queries
    python -m mmrag repl                        # interactive search + ask loop
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

from mmrag import config

LAST_SEARCH = config.RESULTS_DIR / "last_search.json"


# ---------- helpers ----------

def _open_file(path: Path) -> None:
    opener = "open" if platform.system() == "Darwin" else "xdg-open"
    if shutil.which(opener):
        subprocess.run([opener, str(path)], check=False)
    else:
        print(f"(no image viewer available here; open {path} on the host)")


def _save_last(query: str, hits) -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LAST_SEARCH.write_text(json.dumps({"query": query, "hits": [asdict(h) for h in hits]}, indent=1))


def _resolve_image(ref: str) -> Path:
    """An image reference is a rank from the last search, a dataset filename, or a path."""
    if ref.isdigit():
        if not LAST_SEARCH.is_file():
            raise SystemExit("No previous search to pick a rank from. Run `search` first or pass a filename.")
        last = json.loads(LAST_SEARCH.read_text())
        hits = last["hits"]
        n = int(ref)
        if not 1 <= n <= len(hits):
            raise SystemExit(f"Rank must be between 1 and {len(hits)} (last query: \"{last['query']}\").")
        return config.IMAGES_DIR / hits[n - 1]["file"]
    for candidate in (config.IMAGES_DIR / ref, Path(ref)):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"Image not found: {ref}")


def _ask_and_print(image: Path, question: str) -> bool:
    from mmrag.qa import GeminiError, ask

    print(f"\nQ ({image.name}): {question}", flush=True)
    try:
        print(f"A ({config.GEMINI_MODEL}): {ask(image, question)}\n")
        return True
    except GeminiError as e:
        print(f"Error: {e}\n", file=sys.stderr, flush=True)
        return False


def _do_search(retriever, query: str, k: int, save: bool = True, open_sheet: bool = False):
    from mmrag.render import contact_sheet, print_hits

    hits = retriever.search(query, k)
    print_hits(query, hits)
    _save_last(query, hits)
    if save:
        sheet = contact_sheet(query, hits)
        print(f"\nContact sheet: {sheet}")
        if open_sheet:
            _open_file(sheet)
    return hits


# ---------- commands ----------

def cmd_download(args) -> None:
    from mmrag.data import download

    download(args.split, args.limit)


def cmd_index(args) -> None:
    from mmrag import index
    from mmrag.data import download
    from mmrag.embed import Clip

    has_images = config.IMAGES_DIR.is_dir() and any(config.IMAGES_DIR.iterdir())
    if not has_images or args.split or args.limit:
        download(args.split or config.DEFAULT_SPLIT, args.limit)
    index.build(Clip(), batch_size=args.batch_size)


def cmd_search(args) -> None:
    from mmrag.index import Retriever

    retriever = Retriever()
    hits = _do_search(retriever, args.query, args.k, save=not args.no_save, open_sheet=args.open)
    if args.ask and not _ask_and_print(hits[0].path, args.ask):
        sys.exit(1)


def cmd_ask(args) -> None:
    if not _ask_and_print(_resolve_image(args.image), args.question):
        sys.exit(1)


def cmd_eval(args) -> None:
    """Text->image recall@k: use each image's first caption as the query and check
    where that image lands in the ranking."""
    import numpy as np

    from mmrag.index import Retriever

    r = Retriever()
    files = [f for f in r.index.files if r.captions.get(f)]
    if args.n:
        files = files[: args.n]
    if not files:
        raise SystemExit("No captions found; run `python -m mmrag download` first.")
    queries = [r.captions[f][args.caption] for f in files]
    q = r.clip.embed_texts(queries)
    scores = q @ r.index.embeddings.T  # (n_queries, n_images)
    pos = {f: i for i, f in enumerate(r.index.files)}
    target = np.array([pos[f] for f in files])
    ranks = (scores > scores[np.arange(len(files)), target][:, None]).sum(axis=1) + 1

    print(f"\nText->image retrieval on {len(r.index.files)} images, {len(files)} caption queries "
          f"(caption #{args.caption}), {r.index.model}/{r.index.pretrained}")
    for k in args.k:
        print(f"  Recall@{k:<3} {np.mean(ranks <= k) * 100:5.1f}%")
    print(f"  Median rank {int(np.median(ranks))}")


REPL_HELP = """Type a query to search. Commands:
  :ask N <question>   ask Gemini about result N of the last search
  :k N                set how many results to return (now {k})
  :open               open the last contact sheet
  :help               show this help
  :quit               exit (or Ctrl-D)"""


def cmd_repl(args) -> None:
    try:
        import readline  # noqa: F401  (line editing + history)
    except ImportError:
        pass
    from mmrag.index import Retriever
    from mmrag.render import contact_sheet

    print("Loading CLIP and the index…")
    retriever = Retriever()
    k, hits, last_query = args.k, [], None
    print(f"{len(retriever.index.files)} images indexed.\n" + REPL_HELP.format(k=k))
    while True:
        try:
            line = input("\nquery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line in (":q", ":quit", ":exit"):
            return
        if line == ":help":
            print(REPL_HELP.format(k=k))
        elif line.startswith(":k"):
            try:
                k = max(1, int(line.split()[1]))
                print(f"top-k = {k}")
            except (IndexError, ValueError):
                print("usage: :k N")
        elif line == ":open":
            if hits:
                _open_file(contact_sheet(last_query, hits))
            else:
                print("Search for something first.")
        elif line.startswith(":ask"):
            parts = line.split(maxsplit=2)
            if len(parts) < 3 or not parts[1].isdigit():
                print("usage: :ask N <question>")
            elif not hits:
                print("Search for something first.")
            elif not 1 <= int(parts[1]) <= len(hits):
                print(f"N must be between 1 and {len(hits)}")
            else:
                _ask_and_print(hits[int(parts[1]) - 1].path, parts[2])
        elif line.startswith(":"):
            print("Unknown command. :help lists them.")
        else:
            last_query = line
            hits = _do_search(retriever, line, k, save=args.save)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mmrag", description="Text-to-image search over Flickr8k (CLIP) + image Q&A (Gemini).")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("download", help="download a Flickr8k split to data/images")
    s.add_argument("--split", default=config.DEFAULT_SPLIT, choices=["train", "validation", "test"])
    s.add_argument("--limit", type=int, help="only keep the first N images")
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("index", help="embed every image in data/images (downloads the dataset if missing)")
    s.add_argument("--split", choices=["train", "validation", "test"], help=f"(re)download this split first (default {config.DEFAULT_SPLIT})")
    s.add_argument("--limit", type=int, help="only download the first N images")
    s.add_argument("--batch-size", type=int, default=32)
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("search", help="return the top-k images for a text query")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5, help="number of results (default 5)")
    s.add_argument("--open", action="store_true", help="open the contact sheet in the system image viewer")
    s.add_argument("--no-save", action="store_true", help="don't write a contact sheet PNG")
    s.add_argument("--ask", metavar="QUESTION", help="also ask Gemini this question about the top result")
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("ask", help="ask Gemini a question about an image")
    s.add_argument("image", help="rank from the last search (e.g. 1), a dataset filename, or a path")
    s.add_argument("question")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("eval", help="recall@k using dataset captions as queries")
    s.add_argument("-n", type=int, help="only evaluate the first N images")
    s.add_argument("-k", type=int, nargs="+", default=[1, 5, 10])
    s.add_argument("--caption", type=int, default=0, choices=range(5), help="which of the 5 captions to use")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("repl", help="interactive search + ask loop")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--no-save", dest="save", action="store_false", help="don't write contact sheet PNGs")
    s.set_defaults(func=cmd_repl)
    return p


def main(argv: list[str] | None = None) -> None:
    warnings.filterwarnings("ignore", category=UserWarning)  # quiet open_clip/timm notices
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
