"""Port: where conversations come from. Implemented by storage adapters
(claude_code now; a ChatGPT-export or DB source could implement it later)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..domain.models import ConversationRef, ProjectRef


class TranscriptSource(ABC):
    @abstractmethod
    def list_projects(self) -> list[ProjectRef]:
        """All projects in the store, most-recently-active first."""

    @abstractmethod
    def list_conversations(self, project: ProjectRef) -> list[ConversationRef]:
        """Conversations in a project, with display metadata, newest first."""

    @abstractmethod
    def find_project_for_cwd(self, cwd) -> ProjectRef | None:
        """The project whose working directory matches `cwd` (or a parent), if any."""

    @abstractmethod
    def find_by_session(self, session_id: str, project_dir=None) -> ConversationRef | None:
        """The conversation whose id (filename stem) is `session_id`, or None.
        `project_dir` (if given) lets it resolve directly without scanning."""

    @abstractmethod
    def iter_records(self, ref: ConversationRef) -> Iterator[dict]:
        """Yield the raw transcript records for one conversation."""
