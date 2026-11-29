"""Cheap, up-front project snapshot — plain Python, no LLM call.

Meant to run while the user is still speaking (in parallel with Phase 3's
transcription), so the context_gatherer has something to look at the
moment the transcript is ready.
"""

from __future__ import annotations

from dataclasses import dataclass

from voice_prompter.tools.fs_tools import get_project_tree, project_summary
from voice_prompter.tools.safety import AllowList


@dataclass(frozen=True)
class Overview:
    root: str
    tree: str
    summary: str

    def render(self) -> str:
        return f"Project root: {self.root}\n\n{self.summary}\n\nTree:\n{self.tree}"


def build_overview(root: str, allow_list: AllowList, max_depth: int = 3) -> Overview:
    """Builds the cheap up-front snapshot: project tree + manifest/README summary."""
    return Overview(
        root=root,
        tree=get_project_tree(root, allow_list, max_depth=max_depth),
        summary=project_summary(root, allow_list),
    )
