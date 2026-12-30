"""Data models and small text helpers for the simple graph LTM."""

import json
import re
import unicodedata
from datetime import date, datetime
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
RelationName = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*$", max_length=64),
]
MemoryKind = Literal["permanent", "event", "temporary"]
ActionType = Literal["ADD", "NOOP", "UPDATE", "INVALIDATE"]

_STOP_WORDS = {"of", "and", "the", "in", "at", "for", "on", "to", "a", "an"}
_LUCENE_SPECIAL = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def stable_id(prefix: str, *parts: str) -> str:
    key = json.dumps([prefix, *parts], ensure_ascii=False)
    return f"{prefix}_{uuid5(NAMESPACE_URL, key).hex}"


def acronym_of(text: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+", text)
    if len(tokens) < 2:
        return ""

    letters = [t[0].casefold() for t in tokens if t.casefold() not in _STOP_WORDS]
    return "".join(letters) if len(letters) >= 2 else ""


def escape_lucene(text: str) -> str:
    cleaned = _LUCENE_SPECIAL.sub(r"\\\1", text.strip())
    return " ".join(cleaned.split())


def alias_fields(name: str, aliases: list[str] | tuple[str, ...]) -> tuple[list[str], str]:
    merged: dict[str, str] = {}
    for candidate in (name, *aliases):
        norm = normalize_text(candidate)
        if norm:
            merged[norm] = norm

    alias_list = list(merged.keys())
    return alias_list, " | ".join(alias_list)


def approximate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


class LTMModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Message(LTMModel):
    user_id: Text
    user_name: Text
    conversation_id: Text
    source_id: Text
    occurred_at: AwareDatetime
    content: Text


class ExtractedEntity(LTMModel):
    name: Text
    type: Text
    aliases: tuple[str, ...] = ()


class ExtractedFact(LTMModel):
    subject: Text
    relation: RelationName
    object: Text
    fact: Text
    evidence: Text

    memory_kind: MemoryKind = "permanent"
    importance: Score = 0.7
    confidence: Score = 0.9
    pinned: bool = False

    valid_from: date | None = None
    expires_at: date | None = None

    polarity: Literal["positive", "negative", "uncertain"] = "positive"
    is_direct_fact: bool = True

    @model_validator(mode="after")
    def check_dates(self):
        if self.valid_from and self.expires_at and self.expires_at < self.valid_from:
            raise ValueError("expires_at must be on or after valid_from")
        return self


class ExtractionResult(LTMModel):
    should_store: bool
    entities: tuple[ExtractedEntity, ...] = ()
    facts: tuple[ExtractedFact, ...] = ()

    @model_validator(mode="after")
    def check_decision(self):
        if self.should_store != bool(self.facts):
            raise ValueError("should_store must match whether facts are present")
        return self


class AliasMatchDecision(LTMModel):
    matched_entity_id: str | None = None
    confidence: Score = 0.0


class HistoryIntentDecision(LTMModel):
    include_history: bool = False


class MemoryAction(LTMModel):
    fact_index: int
    action: ActionType
    target_rel_id: str | None = None
    reason: str | None = None


class ReconcileResult(LTMModel):
    actions: tuple[MemoryAction, ...] = ()


class RetrievedMemory(LTMModel):
    id: str
    relation: str
    fact: str
    subject_name: str
    object_name: str

    score: float
    hop: int = 0
    pinned: bool = False
    memory_kind: str = "permanent"
    importance: float = 0.7
    mention_count: int = 1

    valid_from: date | None = None
    valid_to: date | None = None
    expires_at: date | None = None
    last_seen_at: datetime | None = None
    episode_id: str | None = None


class IngestResult(LTMModel):
    status: Literal["stored", "replayed", "skipped"]
    episode_id: str | None = None

    added: int = 0
    noop: int = 0
    updated: int = 0
    invalidated: int = 0
    skipped_reason: str | None = None


class MessageIngestionStatus(LTMModel):
    message: Message
    status: Literal["saved", "skipped", "submitted", "never_submitted"]
    skipped_reason: str | None = None


class SkippedMessage(LTMModel):
    episode_id: str
    skipped_reason: str
    source_id: str | None = None
    conversation_id: str | None = None
