# Multimodal RAG warm-up: searching images with text

A terminal tool that takes a text query (for example *"a dog running on the beach"*) and returns
the most relevant [Flickr8k](https://huggingface.co/datasets/jxie/flickr8k) images, ranked.
It can also ask **Google Gemini** a question about any retrieved image.

- **Retrieval:** [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-B/32 (LAION-2B weights)
  puts images and text in one embedding space. Images are embedded once, a query is embedded at
  search time, and the top-k images by cosine similarity are returned.
- **Q&A (bonus):** the retrieved image and the question go to the Gemini API (free tier).
- **Interface:** terminal only. Results print as a ranked table, and a PNG contact sheet of the
  ranked thumbnails is saved to `results/` so you can see the images themselves.

## Quick start (local Python)

Requires Python 3.10+ (tested on 3.12, macOS arm64).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then paste your Gemini key (only needed for `ask`)
python -m mmrag index           # downloads the Flickr8k test split (1,000 images, 137 MB) and embeds it
python -m mmrag search "a dog running on the beach"
```

Get a free Gemini key at <https://aistudio.google.com/apikey>. You can also `export GEMINI_API_KEY=...`
instead of using `.env`.

## Quick start (Docker)

```bash
cp .env.example .env            # add GEMINI_API_KEY
docker compose build            # CPU-only torch; CLIP weights are baked into the image
docker compose run --rm mmrag index
docker compose run --rm mmrag search "a dog running on the beach"
docker compose run --rm mmrag ask 1 "What breed is the dog?"
docker compose run --rm mmrag repl
```

`./data` (images + index) and `./results` (contact sheets) are mounted from the host, so they
survive between runs and you can open the PNGs on the host.

## Commands

| Command | What it does |
|---|---|
| `python -m mmrag index [--split test\|validation\|train] [--limit N]` | Download a split (if needed) and embed every image. |
| `python -m mmrag search "<query>" [-k 5] [--open] [--ask "<question>"]` | Print the top-k images with scores, save a contact sheet, optionally open it and/or ask Gemini about result #1. |
| `python -m mmrag ask <ref> "<question>"` | Ask Gemini about an image. `<ref>` is a rank from the last search (`1`), a dataset filename, or a path. |
| `python -m mmrag repl [-k 5]` | Interactive loop: type queries; `:ask N <question>`, `:k N`, `:open`, `:quit`. |
| `python -m mmrag eval [-n N] [-k 1 5 10]` | Recall@k, using each image's dataset caption as the query. |
| `python -m mmrag download [--split ...] [--limit N]` | Download only. |

Settings (environment variables or `.env`): `GEMINI_API_KEY`, `GEMINI_MODEL` (default
`gemini-3.8-flash`), `CLIP_MODEL` / `CLIP_PRETRAINED` (default `ViT-B-32` / `laion2b_s34b_b79k`),
`MMRAG_SPLIT` (default `test`).

## Example queries

All examples run on the 1,000-image Flickr8k test split. The "dataset caption" column is the
human-written Flickr8k caption for each returned image. It is shown only so you can check results
from the terminal; retrieval never uses captions, only image pixels.

```text
$ python -m mmrag search "a dog running on the beach"

Top 5 for: "a dog running on the beach"

 #   score  image                        dataset caption (for reference)
--  ------  ---------------------------  -------------------------------
 1   0.359  3472364264_dbde5a8d0a.jpg    A dog plays on the beach .
 2   0.347  339350939_6643bfb270.jpg     A black dog chases birds on the shoreline
 3   0.343  533483374_86c5d4c13e.jpg     A brown and white dog is standing on a beach with a tennis ball beside it .
 4   0.337  3363750526_efcedc47a9.jpg    A black and white dog is running on the beach .
 5   0.330  2938747424_64e64784f0.jpg    A pale colored dog runs through a body of water .

Contact sheet: results/a-dog-running-on-the-beach.png
```

![a dog running on the beach](examples/a-dog-running-on-the-beach.png)

```text
Top 5 for: "children playing in a fountain"
 1   0.329  3052196390_c59dd24ca8.jpg    a group of children playing in a sprinkler
 2   0.327  2453971388_76616b6a82.jpg    Two girls running through pool while water sprays over them
 3   0.308  224369028_b1ac40d1fa.jpg     A little blonde girl is standing in front of a water fountain .
 4   0.305  180094434_b0f244832d.jpg     A few younger boys play around a fountain .
 5   0.300  3484649669_7bfe62080b.jpg    A girl with a black swimsuit plays in the sprinkler .
```

![children playing in a fountain](examples/children-playing-in-a-fountain.png)

```text
Top 5 for: "a snowboarder jumping in the air"
 1   0.340  3214237686_6566b8b52f.jpg    a lone snowboarder jumping in the air doing a trick .
 2   0.329  3108732084_565b423162.jpg    A man in a white coat jumps a snowboard .
 3   0.325  3182121297_38c99b2769.jpg    A man wearing goggles snowboards on a half pipe .
 4   0.321  3359530430_249f51972c.jpg    A group of people watching a snowboarder perform a trick .
 5   0.307  3541474181_489f19fae7.jpg    A man snowboards .
```

![a snowboarder jumping in the air](examples/a-snowboarder-jumping-in-the-air.png)

Mixed results, kept to show where it struggles:

```text
Top 5 for: "a man riding a bike on a dirt trail"
 1   0.301  3316725440_9ccd9b5417.jpg    A biker races .
 2   0.300  2932740428_b15384f389.jpg    A man doing a wheelie on a motorcycle .        <- "bike" read as motorbike
 3   0.299  136552115_6dc3e7231c.jpg     A helmeted man jumping off a rock on a mountain bike .
 4   0.288  448252603_7d928c900e.jpg     A boy pointing in a direction on a dirt road . <- dirt road, no bike
 5   0.282  3263395801_5e4cee2b9e.jpg    A dirt biker in the forest .

Top 5 for: "a red car on the street"
 1   0.221  791338571_7f38510bf7.jpg     A bull stands in a field , next to a red car .
 2   0.210  3725202807_12fbfdd207.jpg    A couple in a parking lot .
 3   0.206  3207358897_bfa61fa3c6.jpg    An Asian girl performs a routine with two red flags in a square .
 ...
```

The car query shows a limit of the data rather than the model: Flickr8k is mostly people and
dogs, and this 1,000-image split has almost no street scenes with red cars. The top score (0.22)
is far below a confident match (~0.33), which is a useful signal. A production system could apply
a score threshold and say "no good match".

Contact sheets for all of these are in [`examples/`](examples/).

### Quantitative check

`python -m mmrag eval` uses each image's dataset caption as a query and checks where that image
ranks among all 1,000:

```text
Text->image retrieval on 1000 images, 1000 caption queries (caption #0), ViT-B-32/laion2b_s34b_b79k
  Recall@1     61.2%
  Recall@5     86.1%
  Recall@10    92.9%
  Median rank  1
```

(Using caption #2 instead gives 64.3 / 86.7 / 93.3.)

### Q&A with Gemini

```bash
python -m mmrag search "a dog running on the beach"
python -m mmrag ask 1 "What color is the dog, and what is it doing?"
# or in one step:
python -m mmrag search "a dog running on the beach" --ask "What color is the dog?"
# or interactively:
python -m mmrag repl
query> children playing in a fountain
query> :ask 4 How many children are there?
```

Real output, asking about result #1 of the dog query (the first image in the contact sheet above):

```text
$ python -m mmrag ask 1 "What color is the dog, and what is it doing?"

Q (3472364264_dbde5a8d0a.jpg): What color is the dog, and what is it doing?
A (gemini-3.8-flash): The dog is black (or appears in dark silhouette) and is running across the sandy beach.

$ python -m mmrag ask 1 "Is it a sunny day? What else is in the scene?"

Q (3472364264_dbde5a8d0a.jpg): Is it a sunny day? What else is in the scene?
A (gemini-3.8-flash): Yes, it is a sunny day, indicated by the strong glare on the wet sand and the dark,
sharp shadow cast by the dog. The scene also features a dog running across a sandy beach, with ocean
water, scattered stones, and a rocky, tree-lined coastline in the background.
```

Both answers match the photo, which is backlit: the dog shows as a silhouette with a long shadow
on wet sand. Gemini noticed the lighting and hedged on the dog's true color instead of guessing.

## Notes on my choices

**Embedding model: OpenCLIP ViT-B/32, `laion2b_s34b_b79k` weights.** CLIP is trained to align
images and captions, so text and images can be compared directly. B/32 is the smallest common CLIP
(~150M parameters, ~600 MB of weights). It embeds 1,000 images in about 9 s on an M-series GPU
(MPS); expect roughly a minute on CPU (not measured). I used the LAION-2B weights rather than OpenAI's original
ones because they score higher on zero-shot retrieval at the same size. Swapping models is one
environment variable (`CLIP_MODEL=ViT-L-14 CLIP_PRETRAINED=...`, then re-run `index`).

**Dataset: the Flickr8k test split (1,000 images), from the `jxie/flickr8k` Hugging Face mirror.**
It is a single 137 MB parquet file with image bytes and all five captions, so no 1 GB zip and no
scraping. The task says a subset is enough. `--split train` (6,000 images) or `--limit N` change
the size. Keeping the captions makes `eval` and the reference column in search output possible.

**Vector store: a numpy matrix, no Qdrant.** At this scale exact cosine search is a single matrix-vector product
that takes about 1 ms. A vector database would add a second container and a client library
without changing results. The index is two files (`embeddings.npy`, `manifest.json`). The
manifest records which CLIP model built it, and loading refuses a mismatch instead of returning
garbage. For millions of images I would move to Qdrant or FAISS behind the same `Index.search`
interface.

**Q&A: Gemini through the `google-genai` SDK (`models.generate_content`, image sent inline).**
The default model is `gemini-3.8-flash`, the newest stable Flash model available to my key. Flash
is fast and cheap, and a one-to-three-sentence answer about a 500 px photo needs nothing bigger.
Override it with `GEMINI_MODEL`. The prompt tells the model to answer only from what is visible
and to say when the image can't answer the question. API errors produce a short message with a
hint instead of a stack trace. They cover a missing or invalid key, an unknown model (the hint
lists the Flash models your key can use), depleted prepaid credit, and rate limits.

**Interface: terminal only.** No web UI was wanted. A terminal can't reliably show images
(inline-image protocols differ between iTerm2, kitty, VS Code and Docker), so each search prints
a ranked table and writes a PNG contact sheet. `--open` opens it with the system viewer on the
host. `repl` keeps CLIP loaded, so queries after the first return in well under a second.

**Infra: Dockerfile + docker-compose.** The image uses CPU-only PyTorch wheels (about 1 GB
smaller than the CUDA ones) and downloads the CLIP weights at build time, so runs don't depend on
the Hugging Face Hub. Data and results are bind-mounted volumes. The API key is passed at run time
and never baked into the image (`.env` is in `.dockerignore`). There is one service, since there
is no vector database (see above).

**What didn't work, and limitations**
- I built and tested everything natively (Python 3.12, macOS arm64). Docker isn't installed on my
  machine, so the Dockerfile and compose file are written but **not yet built or run**.
- My first Gemini default was the `gemini-flash-latest` alias, chosen so the code wouldn't break
  when Google retires versioned models. My key returned 404 for it, so I listed the models the key
  could use and pinned `gemini-3.8-flash`. The 404 message now prints that list, so the next person
  doesn't have to look it up.
- While testing, my key's project ran out of prepaid credit after a few calls (HTTP 402). That is
  account billing, not code, but it's why the error handling now covers 402 with a clear message.
- CLIP B/32 struggles with compositional queries: "a man riding a bike on a dirt trail" mixes in
  motorbikes and a dirt road with no bike. It also has no idea of "no match": it always returns
  k results, even for things the dataset doesn't contain (the red car query).
- Scores are cosine similarities in CLIP space. Good matches are usually 0.30–0.36, but the
  absolute value depends on the model, so any threshold would need calibrating per model.

## Project layout

```
mmrag/
  config.py   paths + settings (env / .env overrides)
  data.py     download a Flickr8k split from Hugging Face → data/images/*.jpg + data/captions.json
  embed.py    OpenCLIP wrapper (normalised image and text embeddings; CUDA → MPS → CPU)
  index.py    flat numpy index (data/index/embeddings.npy + manifest.json), Retriever
  qa.py       Gemini visual Q&A
  render.py   terminal table + PNG contact sheet
  cli.py      argparse commands: download, index, search, ask, eval, repl
Dockerfile, docker-compose.yml, requirements.txt, .env.example
examples/     contact sheets for the example queries above
```
