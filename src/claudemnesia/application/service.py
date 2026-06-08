"""Application use-cases — orchestration only, no I/O specifics.

ExtractionService ties a TranscriptSource + the domain extraction + a Renderer + an
OutputSink together. The CLI calls it today; an MCP server will call the same
service (and a future QueryService) tomorrow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..domain.actions import Action, extract_actions, link_to_turns
from ..domain.classify import BlockClassifier, HeuristicClassifier
from ..domain.extraction import extract_conversation
from ..domain.policy import ExtractionPolicy

if TYPE_CHECKING:
    from ..domain.models import Conversation, ConversationRef
    from ..ports.renderer import Renderer
    from ..ports.sink import OutputSink
    from ..ports.source import TranscriptSource


@dataclass
class ExtractionResult:
    conversation: Conversation
    rendered: str
    destination: str | None  # path written, or None for stdout
    source_bytes: int


class ExtractionService:
    def __init__(self, source: TranscriptSource, classifier: BlockClassifier | None = None):
        self.source = source
        self.classifier = classifier or HeuristicClassifier()

    def extract(self, ref: ConversationRef, policy: ExtractionPolicy) -> Conversation:
        records = self.source.iter_records(ref)
        return extract_conversation(
            records,
            policy,
            self.classifier,
            session_id=ref.session_id,
            title=ref.title,
            cwd=ref.cwd,
            source_path=ref.path,
        )

    def actions(self, ref: ConversationRef, policy: ExtractionPolicy | None = None) -> list[Action]:
        """The actions projection: file writes + shell commands, each linked to the
        conversation turn that issued it. A second pass over the same records — the
        dialogue stays in extract(); this is its operational sibling."""
        acts = extract_actions(self.source.iter_records(ref))
        return link_to_turns(acts, self.extract(ref, policy or ExtractionPolicy()))

    def run(
        self, ref: ConversationRef, policy: ExtractionPolicy, renderer: Renderer, sink: OutputSink
    ) -> ExtractionResult:
        conversation = self.extract(ref, policy)
        rendered = renderer.render(conversation, policy)
        destination = sink.emit(rendered)
        source_bytes = ref.path.stat().st_size if ref.path.exists() else 0
        return ExtractionResult(conversation, rendered, destination, source_bytes)
