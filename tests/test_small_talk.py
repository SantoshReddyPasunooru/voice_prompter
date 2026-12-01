from __future__ import annotations

from voice_prompter import small_talk


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModels:
    def __init__(self, text: str) -> None:
        self._text = text

    async def generate_content(self, *, model, contents):
        return _FakeResponse(self._text)


class _FakeAio:
    def __init__(self, text: str) -> None:
        self.models = _FakeModels(text)


class _FakeClient:
    def __init__(self, text: str) -> None:
        self.aio = _FakeAio(text)


async def test_try_small_talk_reply_returns_the_reply_text(monkeypatch):
    monkeypatch.setattr(small_talk, "_get_client", lambda: _FakeClient("Yes, I can hear you!"))
    result = await small_talk.try_small_talk_reply("can you hear me?")
    assert result == "Yes, I can hear you!"


async def test_try_small_talk_reply_returns_none_for_the_sentinel(monkeypatch):
    monkeypatch.setattr(small_talk, "_get_client", lambda: _FakeClient("NOT_SMALL_TALK"))
    result = await small_talk.try_small_talk_reply("open Chrome")
    assert result is None


async def test_try_small_talk_reply_returns_none_for_empty_text(monkeypatch):
    monkeypatch.setattr(small_talk, "_get_client", lambda: _FakeClient(""))
    result = await small_talk.try_small_talk_reply("...")
    assert result is None


async def test_try_small_talk_reply_strips_whitespace(monkeypatch):
    monkeypatch.setattr(small_talk, "_get_client", lambda: _FakeClient("  Yep!  \n"))
    result = await small_talk.try_small_talk_reply("hello?")
    assert result == "Yep!"


async def test_try_small_talk_reply_fails_open_on_classifier_error(monkeypatch):
    # A hiccup here must never silently drop a genuine request -- same
    # fail-open discipline as Phase 20's Gate 2 classifier.
    class _RaisingModels:
        async def generate_content(self, *, model, contents):
            raise RuntimeError("network blip")

    class _RaisingAio:
        models = _RaisingModels()

    class _RaisingClient:
        aio = _RaisingAio()

    monkeypatch.setattr(small_talk, "_get_client", lambda: _RaisingClient())
    result = await small_talk.try_small_talk_reply("can you hear me?")
    assert result is None
