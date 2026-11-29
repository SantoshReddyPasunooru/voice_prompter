"""Semantic search over the user's Apple Notes (macOS only).

Exports notes via AppleScript, redacts secrets the same way file content
is redacted, and keeps a local embedding cache (JSON) keyed by note id +
modification date so unchanged notes are never re-embedded or re-sent to
the embedding model. No vector-database dependency (Chroma) — a flat
cosine-similarity scan over a few hundred notes' worth of vectors is fast
enough in pure Python; move to Chroma (per the roadmap) if the note count
ever makes that scan too slow.

Opt-in (`[notes] enabled` in voice_prompter.toml, default off): indexing
sends note text to Google's embedding model, so nothing here runs unless
the user has explicitly turned it on.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

from google import genai
from google.genai import types

from voice_prompter.tools.safety import redact_secrets

MAX_NOTE_CHARS = 20_000
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
_OSASCRIPT_TIMEOUT = 60
_FIELD_SEP = chr(31)
_RECORD_SEP = chr(30)

DEFAULT_CACHE_DIR = Path(
    os.environ.get("VP_NOTES_CACHE_DIR", str(Path.home() / ".voice_prompter" / "notes_cache"))
)
DEFAULT_INDEX_PATH = Path(
    os.environ.get("VP_NOTES_INDEX_PATH", str(Path.home() / ".voice_prompter" / "notes_index.json"))
)

_EXPORT_SCRIPT = """\
set fieldSep to ASCII character 31
set recordSep to ASCII character 30
set out to ""
tell application "Notes"
    repeat with n in notes
        set noteId to id of n as string
        set noteModified to (modification date of n) as string
        set noteName to name of n
        set noteBody to plaintext of n
        set out to out & noteId & fieldSep & noteModified & fieldSep & ¬
            noteName & fieldSep & noteBody & recordSep
    end repeat
end tell
return out
"""


class NotesError(Exception):
    """Raised when Apple Notes can't be reached, or the embedding API fails."""


def _run_osascript(script: str) -> str:
    try:
        result = subprocess.run(
            ["osascript", "-e", script], capture_output=True, text=True, timeout=_OSASCRIPT_TIMEOUT
        )
    except subprocess.TimeoutExpired as exc:
        raise NotesError("Apple Notes export timed out.") from exc
    if result.returncode != 0:
        raise NotesError(result.stderr.strip() or "osascript failed with no error output.")
    return result.stdout


def export_notes() -> list[dict]:
    """Every note's id, modification-date string, title, and redacted
    plaintext body, straight from Apple Notes."""
    raw = _run_osascript(_EXPORT_SCRIPT)
    notes = []
    for record in raw.split(_RECORD_SEP):
        record = record.strip()
        if not record:
            continue
        note_id, modified, name, body = record.split(_FIELD_SEP, maxsplit=3)
        notes.append(
            {
                "id": note_id,
                "modified": modified,
                "name": name,
                "text": redact_secrets(body[:MAX_NOTE_CHARS]),
            }
        )
    return notes


def _load_index(index_path: Path) -> dict:
    if not index_path.is_file():
        return {}
    return json.loads(index_path.read_text())


def _save_index(index_path: Path, index: dict) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index))


_MAX_BATCH_SIZE = 100  # BatchEmbedContentsRequest caps at 100 requests/call


def _embed(client: genai.Client, texts: list[str], task_type: str) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), _MAX_BATCH_SIZE):
        batch = texts[start : start + _MAX_BATCH_SIZE]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIMENSIONS, task_type=task_type
            ),
        )
        vectors.extend(e.values for e in response.embeddings)
    return vectors


def refresh_index(
    client: genai.Client,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    index_path: Path = DEFAULT_INDEX_PATH,
) -> int:
    """Re-exports notes and (re-)embeds only the ones that are new or whose
    modification date changed since the last refresh. Returns the number of
    notes actually (re-)embedded. Deleted notes are dropped from the index."""
    notes = export_notes()
    index = _load_index(index_path)

    live_ids = {n["id"] for n in notes}
    for stale_id in set(index) - live_ids:
        del index[stale_id]

    to_embed = [n for n in notes if index.get(n["id"], {}).get("modified") != n["modified"]]
    if to_embed:
        vectors = _embed(client, [n["text"] for n in to_embed], task_type="RETRIEVAL_DOCUMENT")
        for note, vector in zip(to_embed, vectors, strict=True):
            index[note["id"]] = {
                "modified": note["modified"],
                "name": note["name"],
                "text": note["text"],
                "embedding": vector,
            }

    cache_dir.mkdir(parents=True, exist_ok=True)
    _save_index(index_path, index)
    return len(to_embed)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def search_notes(
    query: str,
    k: int = 5,
    *,
    client: genai.Client | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    index_path: Path = DEFAULT_INDEX_PATH,
) -> list[dict]:
    """Refreshes the index (incrementally — only changed notes are
    re-embedded) then returns the top `k` notes most relevant to `query`,
    each as {"name", "snippet", "score"}."""
    client = client or genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    refresh_index(client, cache_dir=cache_dir, index_path=index_path)
    index = _load_index(index_path)
    if not index:
        return []

    (query_vector,) = _embed(client, [query], task_type="RETRIEVAL_QUERY")
    scored = sorted(
        (
            {
                "name": entry["name"],
                "snippet": entry["text"][:500],
                "score": _cosine(query_vector, entry["embedding"]),
            }
            for entry in index.values()
        ),
        key=lambda r: r["score"],
        reverse=True,
    )
    return scored[:k]


def build_notes_tools(
    *, cache_dir: Path = DEFAULT_CACHE_DIR, index_path: Path = DEFAULT_INDEX_PATH
) -> list[Callable]:
    """Model-facing tool, bound to `cache_dir`/`index_path`."""

    def search_notes_tool(query: str, k: int = 5) -> list[dict]:
        """Semantic search over the user's Apple Notes. Returns up to `k`
        notes most relevant to `query`, each with its title, a short
        snippet, and a relevance score. Use this for requests that
        reference something the user wrote before (e.g. "like I noted
        last week", "my meeting notes on X") rather than guessing.

        Args:
            query: What to search for.
            k: Maximum number of notes to return.
        """
        return search_notes(query, k, cache_dir=cache_dir, index_path=index_path)

    return [search_notes_tool]
