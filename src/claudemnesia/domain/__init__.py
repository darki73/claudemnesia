"""claudemnesia domain core — pure, provider-agnostic, no I/O."""

from .actions import Action, FileTouch, extract_actions, files_touched, link_to_turns
from .classify import BlockClassifier, Classification, HeuristicClassifier, redundancy
from .extraction import extract_conversation
from .models import Conversation, ConversationRef, Message, ProjectRef, Role, Segment, SegmentKind
from .navigate import GrepHit, dump_segments, grep, outline, recent, since_last_compact
from .policy import ExtractionPolicy
from .search import SearchHit, make_snippet, searchable_text, tokenize
from .segment import segment_text
from .text import clean_text, is_marker

__all__ = [
    "Action",
    "BlockClassifier",
    "Classification",
    "Conversation",
    "ConversationRef",
    "ExtractionPolicy",
    "FileTouch",
    "GrepHit",
    "HeuristicClassifier",
    "Message",
    "ProjectRef",
    "Role",
    "SearchHit",
    "Segment",
    "SegmentKind",
    "clean_text",
    "dump_segments",
    "extract_actions",
    "extract_conversation",
    "files_touched",
    "grep",
    "is_marker",
    "link_to_turns",
    "make_snippet",
    "outline",
    "recent",
    "redundancy",
    "searchable_text",
    "segment_text",
    "since_last_compact",
    "tokenize",
]
