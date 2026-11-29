from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from voice_prompter.tools import notes

pytestmark_live = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run"
)


class _FakeModels:
    """Fake google.genai Client.models — returns a deterministic vector per
    input text (first few chars' ordinals) instead of calling the real API."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_content(self, *, model, contents, config):
        self.calls.append(list(contents))
        vectors = [[float(ord(c)) for c in text[:4].ljust(4)] for text in contents]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vectors])


class _FakeClient:
    def __init__(self) -> None:
        self.models = _FakeModels()


def test_export_notes_parses_applescript_output_and_redacts(monkeypatch):
    fake_key = "AIza" + "A" * 35
    raw = (
        f"id-1{chr(31)}mod-1{chr(31)}First Note{chr(31)}hello {fake_key}{chr(30)}"
        f"id-2{chr(31)}mod-2{chr(31)}Second Note{chr(31)}plain text{chr(30)}"
    )
    monkeypatch.setattr(notes, "_run_osascript", lambda script: raw)
    result = notes.export_notes()
    assert len(result) == 2
    assert result[0]["id"] == "id-1"
    assert result[0]["name"] == "First Note"
    assert "[REDACTED]" in result[0]["text"]
    assert "AIza" not in result[0]["text"]
    assert result[1]["text"] == "plain text"


def test_export_notes_raises_notes_error_on_osascript_failure(monkeypatch):
    def _boom(script):
        raise notes.NotesError("Notes is not running")

    monkeypatch.setattr(notes, "_run_osascript", _boom)
    with pytest.raises(notes.NotesError):
        notes.export_notes()


def test_refresh_index_embeds_new_notes_and_skips_unchanged(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    index_path = tmp_path / "index.json"
    client = _FakeClient()

    notes_v1 = [
        {"id": "a", "modified": "t1", "name": "A", "text": "alpha"},
        {"id": "b", "modified": "t1", "name": "B", "text": "beta"},
    ]
    monkeypatch.setattr(notes, "export_notes", lambda: notes_v1)

    count = notes.refresh_index(client, cache_dir=cache_dir, index_path=index_path)
    assert count == 2
    assert len(client.models.calls[0]) == 2
    index = json.loads(index_path.read_text())
    assert set(index) == {"a", "b"}

    # Re-run with identical notes: nothing should be re-embedded.
    client2 = _FakeClient()
    count2 = notes.refresh_index(client2, cache_dir=cache_dir, index_path=index_path)
    assert count2 == 0
    assert client2.models.calls == []


def test_refresh_index_reembeds_only_changed_note(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    index_path = tmp_path / "index.json"
    client = _FakeClient()
    monkeypatch.setattr(
        notes,
        "export_notes",
        lambda: [
            {"id": "a", "modified": "t1", "name": "A", "text": "alpha"},
            {"id": "b", "modified": "t1", "name": "B", "text": "beta"},
        ],
    )
    notes.refresh_index(client, cache_dir=cache_dir, index_path=index_path)

    client2 = _FakeClient()
    monkeypatch.setattr(
        notes,
        "export_notes",
        lambda: [
            {"id": "a", "modified": "t2", "name": "A", "text": "alpha updated"},  # changed
            {"id": "b", "modified": "t1", "name": "B", "text": "beta"},  # unchanged
        ],
    )
    count = notes.refresh_index(client2, cache_dir=cache_dir, index_path=index_path)
    assert count == 1
    assert client2.models.calls == [["alpha updated"]]


def test_refresh_index_drops_deleted_notes(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    index_path = tmp_path / "index.json"
    client = _FakeClient()
    monkeypatch.setattr(
        notes,
        "export_notes",
        lambda: [
            {"id": "a", "modified": "t1", "name": "A", "text": "alpha"},
            {"id": "b", "modified": "t1", "name": "B", "text": "beta"},
        ],
    )
    notes.refresh_index(client, cache_dir=cache_dir, index_path=index_path)

    client2 = _FakeClient()
    monkeypatch.setattr(
        notes, "export_notes", lambda: [{"id": "a", "modified": "t1", "name": "A", "text": "alpha"}]
    )
    notes.refresh_index(client2, cache_dir=cache_dir, index_path=index_path)
    index = json.loads(index_path.read_text())
    assert set(index) == {"a"}


def test_cosine_identical_vectors_is_one():
    assert notes._cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors_is_zero():
    assert notes._cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_zero_vector_is_zero_not_a_crash():
    assert notes._cosine([0.0, 0.0], [1.0, 2.0]) == 0.0


def test_search_notes_ranks_by_similarity_to_query(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    index_path = tmp_path / "index.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(
        json.dumps(
            {
                "a": {
                    "modified": "t1",
                    "name": "Close match",
                    "text": "x",
                    "embedding": [1.0, 0.0],
                },
                "b": {"modified": "t1", "name": "Far match", "text": "y", "embedding": [0.0, 1.0]},
            }
        )
    )

    class _QueryClient:
        def __init__(self) -> None:
            self.models = SimpleNamespace(
                embed_content=lambda **kwargs: SimpleNamespace(
                    embeddings=[SimpleNamespace(values=[1.0, 0.0])]
                )
            )

    monkeypatch.setattr(notes, "export_notes", lambda: [])
    monkeypatch.setattr(notes, "refresh_index", lambda *a, **k: 0)
    results = notes.search_notes(
        "query", k=5, client=_QueryClient(), cache_dir=cache_dir, index_path=index_path
    )
    assert results[0]["name"] == "Close match"
    assert results[0]["score"] > results[1]["score"]


def test_search_notes_returns_empty_list_when_index_empty(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    index_path = tmp_path / "index.json"
    monkeypatch.setattr(notes, "export_notes", lambda: [])
    monkeypatch.setattr(notes, "refresh_index", lambda *a, **k: 0)
    results = notes.search_notes(
        "query", client=_FakeClient(), cache_dir=cache_dir, index_path=index_path
    )
    assert results == []


def test_build_notes_tools_returns_one_tool():
    tools = notes.build_notes_tools()
    assert len(tools) == 1
    assert tools[0].__name__ == "search_notes_tool"


@pytest.mark.live
@pytestmark_live
def test_live_export_notes_against_real_apple_notes():
    """No fixed content expectations — whatever's actually in Apple Notes
    on this machine varies — this proves the real AppleScript export and
    secret-redaction round-trip work end to end."""
    exported = notes.export_notes()
    assert isinstance(exported, list)
    for note in exported[:5]:
        assert note["id"]
        assert note["modified"]
        assert isinstance(note["text"], str)


@pytest.mark.live
@pytestmark_live
def test_live_search_notes_against_real_apple_notes(tmp_path):
    """Real embedding API round-trip, using a throwaway cache so this
    doesn't disturb the user's actual ~/.voice_prompter cache."""
    import os as _os

    from google import genai

    client = genai.Client(api_key=_os.environ["GOOGLE_API_KEY"])
    cache_dir = tmp_path / "cache"
    index_path = tmp_path / "index.json"

    exported = notes.export_notes()
    if not exported:
        pytest.skip("no notes in Apple Notes on this machine")

    results = notes.search_notes(
        exported[0]["name"], k=3, client=client, cache_dir=cache_dir, index_path=index_path
    )
    assert results
    assert all({"name", "snippet", "score"} <= set(r) for r in results)
    # Searching for a note's own title should surface it near the top.
    assert exported[0]["name"] in {r["name"] for r in results}
