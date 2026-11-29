import asyncio

from adk_atr_guardrail import AtrGuardrailPlugin

from voice_prompter.plugins import ScopedAtrGuardrailPlugin


def test_before_run_and_before_tool_callbacks_are_unchanged():
    # Only before_model_callback should be overridden — the other two
    # still provide real protection (malicious user message / tool args).
    assert ScopedAtrGuardrailPlugin.before_run_callback is AtrGuardrailPlugin.before_run_callback
    assert ScopedAtrGuardrailPlugin.before_tool_callback is AtrGuardrailPlugin.before_tool_callback
    assert (
        ScopedAtrGuardrailPlugin.before_model_callback
        is not AtrGuardrailPlugin.before_model_callback
    )


def test_before_model_callback_always_returns_none():
    plugin = ScopedAtrGuardrailPlugin()
    # Even with inputs that would plausibly match a threat rule, this hook
    # must no-op — that's the whole point of the override.
    result = asyncio.run(
        plugin.before_model_callback(
            callback_context=None,  # not touched by the overridden method
            llm_request=None,
        )
    )
    assert result is None
