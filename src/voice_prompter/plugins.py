"""App-level plugin wiring, where a plugin's default behavior needed
adjusting for this app specifically.
"""

from __future__ import annotations

from adk_atr_guardrail import AtrGuardrailPlugin
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse


class ScopedAtrGuardrailPlugin(AtrGuardrailPlugin):
    """AtrGuardrailPlugin, minus the before_model_callback scan.

    AtrGuardrailPlugin enforces its rules at three points: the raw user
    message (before_run_callback), tool arguments (before_tool_callback),
    and the *entire assembled model prompt* (before_model_callback) — the
    last of which includes every file context_gatherer legitimately read
    and quoted.

    Live-tested and confirmed: with the default plugin, ordinary benign
    requests were blocked as false positives purely because the source
    code context_gatherer quoted contained patterns ATR's rules associate
    with attacks — e.g. "add a docstring to check_credentials in
    config.py" was blocked as "Credential File Theft from Agent
    Environment", and "add a docstring to resolve_model in config.py" as
    "LangChain Template Injection". Since reading and quoting real source
    code is this app's core purpose, scanning it against rules tuned for
    malicious *input* defeats the feature rather than protecting it.

    before_run_callback (the user's own message) and before_tool_callback
    (tool arguments) are unaffected — those still provide real protection
    against a malicious spoken/typed request or a crafted tool argument.
    """

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        return None
