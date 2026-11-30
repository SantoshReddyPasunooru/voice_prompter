"""Google Search grounding, via Gemini's own built-in search tool -- unlike
every other connector here, there's no hand-rolled API call to write: Gemini
performs the search internally and returns grounded results directly in its
response, using the same GOOGLE_API_KEY already configured for the whole
project. No separate credential, no OAuth.

The one real wrinkle: ADK's built-in tools (google_search) don't mix with an
agent's own custom function tools by default -- every agent in this
pipeline already has some (read_file_tool, search_files_tool, ...), so
bypass_multi_tools_limit=True is required, not optional. Confirmed live
(not just trusted from the flag's docstring) that a single agent call can
actually use both kinds of tool together once it's set.
"""

from __future__ import annotations

from google.adk.tools.google_search_tool import GoogleSearchTool


def build_google_search_tools() -> list[GoogleSearchTool]:
    """A fresh GoogleSearchTool instance, not the shared `google_search`
    singleton ADK exports -- that singleton defaults
    bypass_multi_tools_limit to False, which would conflict with every
    other tool these agents already have."""
    return [GoogleSearchTool(bypass_multi_tools_limit=True)]
