"""Visual question answering over a retrieved image with the Gemini API."""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path

from mmrag import config

PROMPT = (
    "You are looking at a photo retrieved by an image search engine. "
    "Answer the user's question about this photo in one to three sentences, "
    "based only on what is visible. If the photo does not show enough to answer, say so.\n\n"
    "Question: {question}"
)


class GeminiError(RuntimeError):
    pass


def _flash_models(client) -> list[str]:
    """Flash models this key can call with generateContent (best effort, for error hints)."""
    try:
        names = [
            m.name.removeprefix("models/") for m in client.models.list()
            if "generateContent" in (m.supported_actions or [])
            and "flash" in m.name and "image" not in m.name
        ]
    except Exception:
        return []
    # Newest first, stable models before previews.
    return sorted(sorted(names, reverse=True), key=lambda n: "preview" in n)[:5]


def ask(image_path: Path, question: str, model: str | None = None) -> str:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise GeminiError(
            "GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey, "
            "then `export GEMINI_API_KEY=...` or put it in a .env file in the project root."
        )

    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=api_key)
    mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    try:
        response = client.models.generate_content(
            model=model or config.GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=image_path.read_bytes(), mime_type=mime),
                PROMPT.format(question=question),
            ],
        )
    except errors.APIError as e:
        hint = ""
        if e.code == 404:
            available = _flash_models(client)
            hint = "\nSet GEMINI_MODEL (in .env) to a model your key can use"
            hint += f", e.g. {', '.join(available)}" if available else ""
        elif e.code == 402:
            hint = ("\nThis key's project is on prepaid billing with no credit left. Add credit in "
                    "AI Studio, or use a key from a project on the free tier.")
        elif e.code == 429:
            hint = " (free-tier rate limit hit: wait a minute and retry)"
        raise GeminiError(f"Gemini API error {e.code}: {e.message}{hint}") from e
    return (response.text or "").strip() or "(Gemini returned an empty answer)"
