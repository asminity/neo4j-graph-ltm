"""Simple Neo4j graph LTM store: :Entity -[:REL]-> :Entity + :Episode."""

import argparse
import asyncio
import json
import logging
import math
import os
import sys
from collections.abc import Iterable
from datetime import date, datetime, timezone
from functools import partial
from typing import Any
from uuid import uuid4

from neo4j import RoutingControl

from .ltm_extractor import (
    EmbedCall,
    ModelCall,
    confirm_entity_match,
    configured_embedder,
    decide_memory_actions,
    detect_history_intent,
    extract,
    ground_facts,
)
from .ltm_models import (
    ExtractedEntity,
    ExtractedFact,
    IngestResult,
    Message,
    MessageIngestionStatus,
    RetrievedMemory,
    SkippedMessage,
    acronym_of,
    alias_fields,
    approximate_tokens,
    escape_lucene,
    normalize_text,
    stable_id,
)
from .memory_config import EmbeddingConfig, MemoryConfig
from .memory_db import MemoryDatabase

logger = logging.getLogger(__name__)
_ACTIVE_FACT = "r.valid_to IS NULL AND (r.expires_at IS NULL OR r.expires_at >= $today)"


def _to_native_date(value: Any) -> date | None:
    if value is None:
        return None
    if hasattr(value, "to_native"):
        value = value.to_native()
    if isinstance(value, datetime):
        return value.date()
    return value


def _to_native_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if hasattr(value, "to_native"):
        return value.to_native()
    return value


def _check_replay(record: Any, message: Message):
    if (
        record["content"] != message.content
        or _to_native_datetime(record["occurred_at"]) != message.occurred_at
    ):
        raise ValueError("This source_id already identifies a different message")


def _episode_id(message: Message) -> str:
    return stable_id("ep", message.user_id, message.conversation_id, message.source_id)


def format_context(memories: list[RetrievedMemory]) -> str:
    if not memories:
        return ""

    lines = ["Relevant things you remember about the user:"]
    for mem in memories:
        tags: list[str] = []
        if mem.pinned:
            tags.append("pinned")
        if mem.valid_to is not None:
            tags.append(f"past: ended {mem.valid_to.isoformat()}")
        elif mem.valid_from is not None:
            tags.append(f"since {mem.valid_from.isoformat()}")

        prefix = f"[{' | '.join(tags)}] " if tags else ""
        lines.append(f"- {prefix}{mem.fact}")

    return "\n".join(lines)


def _rrf_scores(lexical_rows, vector_rows) -> dict[str, float]:
    """Fuse two rankings and scale the theoretical maximum to one."""
    rank_constant = 60
    scale = (rank_constant + 1) / 2
    scores: dict[str, float] = {}
    for rows in (lexical_rows, vector_rows):
        for rank, row in enumerate(rows, start=1):
            row_id = row["id"]
            scores[row_id] = scores.get(row_id, 0.0) + scale / (rank_constant + rank)
    return scores


class LTMStore:
    def __init__(
        self,
        db: MemoryDatabase,
        *,
        model: ModelCall | None = None,
        embedder: EmbedCall | None = None,
        min_confidence: float = 0.7,
        alias_match_confidence: float = 0.75,
    ):
        self.db = db
        self.model = model
        self.min_confidence = min_confidence
        self.alias_match_confidence = alias_match_confidence
        self._bg_tasks: set[asyncio.Task] = set()

        self.embedder = (
            embedder if embedder is not None
            else partial(configured_embedder, config=EmbeddingConfig.load())
        )

    def ingest_background(self, message: Message) -> asyncio.Task:
        """Schedule memory ingestion off the chat response path."""
        task = asyncio.create_task(self.ingest(message))
        self._bg_tasks.add(task)
        task.add_done_callback(self._log_background_error)
        return task

    def _log_background_error(self, task: asyncio.Task):
        self._bg_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.exception("Background LTM ingest failed", exc_info=exc)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = await self.embedder(texts)
        if len(vectors) != len(texts) or any(
            not vector or not all(math.isfinite(value) for value in vector) or not any(vector)
            for vector in vectors
        ):
            raise ValueError("Embedder must return one finite, nonzero vector per text")
        return vectors

    async def _find_exact_alias(
        self,
        user_id: str,
        names: list[str],
    ) -> dict[str, Any] | None:
        normalized = [n for n in (normalize_text(x) for x in names) if n]
        if not normalized:
            return None

        rows, _, _ = await self.db.driver.execute_query(
            "MATCH (e:Entity {user_id: $user_id}) "
            "WHERE e.type <> 'user' "
            "AND ANY(alias IN $norms WHERE alias IN coalesce(e.aliases, []) "
            "OR toLower(e.name) = alias) "
            "RETURN e.id AS id, e.name AS name, e.type AS type, "
            "coalesce(e.aliases, []) AS aliases "
            "LIMIT 1",
            user_id=user_id,
            norms=normalized,
            database_=self.db.database,
        )
        return dict(rows[0]) if rows else None

    async def _find_entity_candidates(
        self,
        user_id: str,
        mention: ExtractedEntity,
        embedding: list[float] | None,
        *,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        candidates: dict[str, dict[str, Any]] = {}
        terms = [mention.name, *mention.aliases]
        for candidate_name in list(terms):
            acr = acronym_of(candidate_name)
            if acr:
                terms.append(acr)

        escaped_terms = [escape_lucene(t) for t in terms if escape_lucene(t)]
        if escaped_terms:
            query_str = " OR ".join(escaped_terms)
            rows, _, _ = await self.db.driver.execute_query(
                "CYPHER 25 "
                "MATCH (node:Entity) "
                "SEARCH node IN (FULLTEXT INDEX ltm_entity_search FOR $q LIMIT $k) "
                "SCORE AS score "
                "WHERE node.user_id = $user_id AND node.type <> 'user' "
                "RETURN node.id AS id, node.name AS name, node.type AS type, "
                "coalesce(node.aliases, []) AS aliases, score "
                "ORDER BY score DESC LIMIT $limit",
                q=query_str,
                k=max(25, limit * 5),
                user_id=user_id,
                limit=limit,
                database_=self.db.database,
            )
            for row in rows:
                candidates[row["id"]] = dict(row)

        # Acronym fallback: match incoming short token (e.g. "IIITN") against existing names.
        norm_name = normalize_text(mention.name)
        if 2 <= len(norm_name) <= 10 and " " not in norm_name:
            rows, _, _ = await self.db.driver.execute_query(
                "MATCH (e:Entity {user_id: $user_id}) "
                "WHERE e.type <> 'user' "
                "RETURN e.id AS id, e.name AS name, e.type AS type, "
                "coalesce(e.aliases, []) AS aliases "
                "LIMIT 200",
                user_id=user_id,
                database_=self.db.database,
            )
            for row in rows:
                if acronym_of(row["name"]) == norm_name:
                    candidates.setdefault(row["id"], dict(row))

        if embedding is not None:
            rows, _, _ = await self.db.driver.execute_query(
                "CYPHER 25 "
                "MATCH (node:Entity) "
                "SEARCH node IN (VECTOR INDEX ltm_entity_embedding FOR $vec LIMIT $k) "
                "SCORE AS score "
                "WHERE node.user_id = $user_id AND node.type <> 'user' "
                "RETURN node.id AS id, node.name AS name, node.type AS type, "
                "coalesce(node.aliases, []) AS aliases, score "
                "ORDER BY score DESC LIMIT $limit",
                k=max(25, limit * 5),
                vec=embedding,
                user_id=user_id,
                limit=limit,
                database_=self.db.database,
            )
            for row in rows:
                candidates.setdefault(row["id"], dict(row))

        return list(candidates.values())[:limit]

    async def _resolve_entities(
        self,
        message: Message,
        entities: tuple[ExtractedEntity, ...],
        facts: list[ExtractedFact],
    ) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        """Map raw mention names to entity IDs and prepare node upserts."""
        user_id = message.user_id
        user_norm = normalize_text(message.user_name)
        mention_by_norm: dict[str, ExtractedEntity] = {
            normalize_text(ent.name): ent for ent in entities
        }
        for ent in entities:
            for alias in ent.aliases:
                norm_alias = normalize_text(alias)
                if norm_alias and norm_alias not in mention_by_norm:
                    mention_by_norm[norm_alias] = ent

        required_names: list[str] = []
        for fact in facts:
            for raw_name in (fact.subject, fact.object):
                if raw_name not in required_names:
                    required_names.append(raw_name)

        name_to_id: dict[str, str] = {}
        user_aliases, user_alias_text = alias_fields(message.user_name, ())
        entity_records: dict[str, dict[str, Any]] = {
            user_id: {
                "id": user_id,
                "name": message.user_name,
                "type": "user",
                "aliases": user_aliases,
                "alias_text": user_alias_text,
                "embedding": None,
            }
        }

        to_embed: list[str] = []
        unique_mentions: list[ExtractedEntity] = []
        seen_mention_norms: set[str] = set()
        for raw_name in required_names:
            norm = normalize_text(raw_name)
            if raw_name.upper() == "USER" or norm == user_norm:
                name_to_id[raw_name] = user_id
                continue

            mention = mention_by_norm.get(
                norm,
                ExtractedEntity(name=raw_name, type="other"),
            )
            m_norm = normalize_text(mention.name)
            if m_norm not in seen_mention_norms:
                seen_mention_norms.add(m_norm)
                unique_mentions.append(mention)
                to_embed.append(f"{mention.name} ({mention.type})")

        embeddings = await self._embed(to_embed)
        embed_map = {
            normalize_text(mention.name): vector
            for mention, vector in zip(unique_mentions, embeddings, strict=True)
        }

        resolved_by_norm: dict[str, str] = {}
        for mention in unique_mentions:
            norm = normalize_text(mention.name)
            all_names = [mention.name, *mention.aliases]
            hit = await self._find_exact_alias(user_id, all_names)
            if hit is None:
                candidates = await self._find_entity_candidates(
                    user_id,
                    mention,
                    embed_map.get(norm),
                )
                matched_id = await confirm_entity_match(
                    mention,
                    candidates,
                    self.model,
                    min_confidence=self.alias_match_confidence,
                )
                if matched_id:
                    hit = next(c for c in candidates if c["id"] == matched_id)

            if hit is not None:
                ent_id = hit["id"]
                aliases, alias_text = alias_fields(
                    hit["name"],
                    (*hit.get("aliases", ()), mention.name, *mention.aliases),
                )
                entity_records[ent_id] = {
                    "id": ent_id,
                    "name": hit["name"],
                    "type": hit["type"],
                    "aliases": aliases,
                    "alias_text": alias_text,
                    "embedding": embed_map.get(norm),
                }
            else:
                ent_id = stable_id("ent", user_id, mention.type.casefold(), norm)
                aliases, alias_text = alias_fields(mention.name, mention.aliases)
                entity_records[ent_id] = {
                    "id": ent_id,
                    "name": mention.name,
                    "type": mention.type,
                    "aliases": aliases,
                    "alias_text": alias_text,
                    "embedding": embed_map.get(norm),
                }

            resolved_by_norm[norm] = ent_id
            for alias in mention.aliases:
                resolved_by_norm[normalize_text(alias)] = ent_id

        for raw_name in required_names:
            if raw_name in name_to_id:
                continue
            norm = normalize_text(raw_name)
            name_to_id[raw_name] = resolved_by_norm[norm]

        return name_to_id, entity_records

    async def _active_rels_for_entities(
        self,
        user_id: str,
        entity_ids: list[str],
    ) -> list[dict[str, Any]]:
        if not entity_ids:
            return []

        rows, _, _ = await self.db.driver.execute_query(
            "MATCH (s:Entity {user_id: $user_id})-[r:REL {user_id: $user_id}]->"
            "(o:Entity {user_id: $user_id}) "
            "WHERE r.valid_to IS NULL AND (s.id IN $ids OR o.id IN $ids) "
            "RETURN r.id AS id, s.id AS subject_id, r.relation AS relation, "
            "o.id AS object_id, r.fact AS fact, "
            "coalesce(r.memory_kind, 'permanent') AS memory_kind "
            "LIMIT 100",
            user_id=user_id,
            ids=entity_ids,
            database_=self.db.database,
        )
        return [dict(row) for row in rows]

    async def find_unsaved_messages(self, messages: Iterable[Message]) -> list[Message]:
        """Return input messages without a stored episode, preserving input order."""
        return [
            result.message
            for result in await self.get_message_statuses(messages)
            if result.status != "saved"
        ]

    async def get_message_statuses(
        self, messages: Iterable[Message],
    ) -> list[MessageIngestionStatus]:
        """Return the recorded ingestion status of each input message in order."""
        candidates = [(_episode_id(message), message) for message in messages]
        if not candidates:
            return []

        owners_by_id = {episode_id: message.user_id for episode_id, message in candidates}
        rows, _, _ = await self.db.driver.execute_query(
            "UNWIND $candidates AS candidate "
            "OPTIONAL MATCH (ep:Episode {id: candidate.id, user_id: candidate.user_id}) "
            "OPTIONAL MATCH (submission:MessageSubmission "
            "{id: candidate.id, user_id: candidate.user_id}) WHERE ep IS NULL "
            "RETURN candidate.id AS id, CASE "
            "WHEN ep IS NOT NULL THEN 'saved' "
            "WHEN submission.skipped_reason IS NOT NULL THEN 'skipped' "
            "WHEN submission IS NOT NULL THEN 'submitted' ELSE 'never_submitted' END AS status, "
            "submission.skipped_reason AS skipped_reason",
            candidates=[
                {"id": episode_id, "user_id": user_id}
                for episode_id, user_id in owners_by_id.items()
            ],
            database_=self.db.database,
            routing_=RoutingControl.READ,
        )
        outcomes = {row["id"]: row for row in rows}
        return [
            MessageIngestionStatus(
                message=message,
                status=outcomes[episode_id]["status"],
                skipped_reason=outcomes[episode_id]["skipped_reason"],
            )
            for episode_id, message in candidates
        ]

    async def list_skipped_messages(self, user_id: str) -> list[SkippedMessage]:
        """Return recorded skips for a user that still have no saved episode."""
        rows, _, _ = await self.db.driver.execute_query(
            "MATCH (submission:MessageSubmission {user_id: $user_id}) "
            "WHERE submission.skipped_reason IS NOT NULL AND NOT EXISTS { "
            "MATCH (:Episode {id: submission.id, user_id: $user_id}) } "
            "RETURN submission.id AS episode_id, submission.skipped_reason AS skipped_reason, "
            "submission.source_id AS source_id, submission.conversation_id AS conversation_id",
            user_id=user_id,
            database_=self.db.database,
            routing_=RoutingControl.READ,
        )
        return [SkippedMessage(**dict(row)) for row in rows]

    async def _record_skip(self, episode_id: str, message: Message, reason: str) -> IngestResult:
        await self.db.driver.execute_query(
            "MATCH (submission:MessageSubmission {id: $id, user_id: $user_id}) "
            "SET submission.skipped_reason = $reason, submission.source_id = $source_id, "
            "submission.conversation_id = $conversation_id",
            id=episode_id,
            user_id=message.user_id,
            reason=reason,
            source_id=message.source_id,
            conversation_id=message.conversation_id,
            database_=self.db.database,
        )
        return IngestResult(status="skipped", skipped_reason=reason)

    async def ingest(self, message: Message) -> IngestResult:
        episode_id = _episode_id(message)

        # Step 1: check for a replay or record submission before calling the model.
        rows, _, _ = await self.db.driver.execute_query(
            "OPTIONAL MATCH (ep:Episode {id: $id, user_id: $user_id}) "
            "FOREACH (_ IN CASE WHEN ep IS NULL THEN [1] ELSE [] END | "
            "MERGE (:MessageSubmission {id: $id, user_id: $user_id})) "
            "RETURN ep IS NOT NULL AS saved, ep.content AS content, ep.occurred_at AS occurred_at",
            id=episode_id,
            user_id=message.user_id,
            database_=self.db.database,
        )
        if rows[0]["saved"]:
            _check_replay(rows[0], message)
            return IngestResult(status="replayed", episode_id=episode_id)

        # Step 2: skip empty messages only; let the LLM decide what is durable.
        if not message.content.strip():
            return await self._record_skip(episode_id, message, "empty")

        # Step 3: LLM extraction + minimal domain-free grounding.
        extraction = await extract(message, self.model)
        if not extraction.should_store:
            return await self._record_skip(episode_id, message, "nothing_durable")

        grounded = ground_facts(
            extraction,
            message,
            min_confidence=self.min_confidence,
        )
        if not grounded:
            return await self._record_skip(episode_id, message, "ungrounded")

        # Step 4: 3-step entity resolution (exact alias -> search -> LLM confirm).
        name_to_id, entity_records = await self._resolve_entities(
            message,
            extraction.entities,
            grounded,
        )
        resolved_facts = [
            (fact, name_to_id[fact.subject], name_to_id[fact.object])
            for fact in grounded
        ]

        # Step 5: reconcile against active memories touching those entities.
        touched_ids = list({
            eid for _, sub_id, obj_id in resolved_facts for eid in (sub_id, obj_id)
        })
        existing_rels = await self._active_rels_for_entities(
            message.user_id,
            touched_ids,
        )
        actions = await decide_memory_actions(
            resolved_facts,
            existing_rels,
            self.model,
        )

        fact_texts = list(dict.fromkeys(
            fact.fact
            for (fact, _, _), (action, _) in zip(resolved_facts, actions, strict=True)
            if action in {"ADD", "UPDATE"} and fact.polarity != "negative"
        ))
        fact_embeddings = dict(zip(fact_texts, await self._embed(fact_texts), strict=True))

        # Step 6: write everything in one transaction.
        now = datetime.now(timezone.utc)
        today = message.occurred_at.date()

        async def _commit(tx):
            token = uuid4().hex
            cursor = await tx.run(
                "MERGE (ep:Episode {id: $id, user_id: $user_id}) "
                "ON CREATE SET ep.conversation_id = $conversation_id, "
                "ep.source_id = $source_id, ep.content = $content, "
                "ep.occurred_at = $occurred_at, ep.created_at = $now, "
                "ep.write_token = $token "
                "RETURN ep.content AS content, ep.occurred_at AS occurred_at, "
                "ep.write_token AS token",
                id=episode_id,
                user_id=message.user_id,
                conversation_id=message.conversation_id,
                source_id=message.source_id,
                content=message.content,
                occurred_at=message.occurred_at,
                now=now,
                token=token,
            )
            record = await cursor.single(strict=True)
            _check_replay(record, message)
            if record["token"] != token:
                return IngestResult(status="replayed", episode_id=episode_id)

            for ent in entity_records.values():
                await tx.run(
                    "MERGE (e:Entity {id: $id, user_id: $user_id}) "
                    "ON CREATE SET e.name = $name, e.type = $type, "
                    "e.created_at = $now "
                    "SET e.aliases = $aliases, e.alias_text = $alias_text, "
                    "e.updated_at = $now "
                    "FOREACH (_ IN CASE WHEN $embedding IS NULL THEN [] ELSE [1] END | "
                    "SET e.embedding = $embedding)",
                    id=ent["id"],
                    user_id=message.user_id,
                    name=ent["name"],
                    type=ent["type"],
                    aliases=ent["aliases"],
                    alias_text=ent["alias_text"],
                    embedding=ent["embedding"],
                    now=now,
                )
                if ent["id"] != message.user_id:
                    await tx.run(
                        "MATCH (ep:Episode {id: $ep_id, user_id: $user_id}), "
                        "(e:Entity {id: $ent_id, user_id: $user_id}) "
                        "MERGE (ep)-[:MENTIONS]->(e)",
                        ep_id=episode_id,
                        ent_id=ent["id"],
                        user_id=message.user_id,
                    )

            added = 0
            noop = 0
            updated = 0
            invalidated = 0

            for (fact, sub_id, obj_id), (action, target_id) in zip(
                resolved_facts,
                actions,
            ):
                if action == "NOOP":
                    if target_id:
                        await tx.run(
                            "MATCH ()-[r:REL {id: $rel_id, user_id: $user_id}]->() "
                            "SET r.last_seen_at = $now, "
                            "r.mention_count = coalesce(r.mention_count, 1) + 1",
                            rel_id=target_id,
                            user_id=message.user_id,
                            now=now,
                        )
                    noop += 1
                    continue

                if action == "INVALIDATE" and target_id:
                    await tx.run(
                        "MATCH ()-[r:REL {id: $rel_id, user_id: $user_id}]->() "
                        "SET r.valid_to = $today",
                        rel_id=target_id,
                        user_id=message.user_id,
                        today=today,
                    )
                    invalidated += 1
                    continue

                if fact.polarity == "negative":
                    noop += 1
                    continue

                new_rel_id = stable_id(
                    "rel",
                    message.user_id,
                    episode_id,
                    sub_id,
                    fact.relation,
                    obj_id,
                    fact.fact,
                )
                if action == "UPDATE" and target_id:
                    await tx.run(
                        "MATCH ()-[old:REL {id: $old_id, user_id: $user_id}]->() "
                        "SET old.valid_to = $today, old.superseded_by = $new_id",
                        old_id=target_id,
                        user_id=message.user_id,
                        today=today,
                        new_id=new_rel_id,
                    )
                    updated += 1
                else:
                    added += 1

                await tx.run(
                    "MATCH (s:Entity {id: $sub_id, user_id: $user_id}), "
                    "(o:Entity {id: $obj_id, user_id: $user_id}) "
                    "MERGE (s)-[r:REL {id: $rel_id}]->(o) "
                    "ON CREATE SET r.user_id = $user_id, "
                    "r.relation = $relation, r.fact = $fact, r.embedding = $embedding, "
                    "r.evidence = $evidence, r.confidence = $confidence, "
                    "r.importance = $importance, r.pinned = $pinned, "
                    "r.memory_kind = $memory_kind, r.valid_from = $valid_from, "
                    "r.valid_to = null, r.expires_at = $expires_at, "
                    "r.mention_count = 1, r.first_seen_at = $now, "
                    "r.last_seen_at = $now, r.episode_id = $episode_id, "
                    "r.superseded_by = null",
                    sub_id=sub_id,
                    obj_id=obj_id,
                    user_id=message.user_id,
                    rel_id=new_rel_id,
                    relation=fact.relation,
                    fact=fact.fact,
                    embedding=fact_embeddings[fact.fact],
                    evidence=fact.evidence,
                    confidence=fact.confidence,
                    importance=fact.importance,
                    pinned=fact.pinned,
                    memory_kind=fact.memory_kind,
                    valid_from=fact.valid_from,
                    expires_at=fact.expires_at,
                    now=now,
                    episode_id=episode_id,
                )

            await tx.run(
                "MATCH (ep:Episode {id: $id, user_id: $user_id}) "
                "REMOVE ep.write_token "
                "WITH ep "
                "OPTIONAL MATCH (submission:MessageSubmission {id: $id, user_id: $user_id}) "
                "DELETE submission",
                id=episode_id,
                user_id=message.user_id,
            )
            return IngestResult(
                status="stored",
                episode_id=episode_id,
                added=added,
                noop=noop,
                updated=updated,
                invalidated=invalidated,
            )

        async with self.db.driver.session(database=self.db.database) as session:
            return await session.execute_write(_commit)

    async def retrieve(
        self,
        user_id: str,
        query: str,
        *,
        top_k: int = 10,
        token_budget: int | None = None,
        include_history: bool | None = None,
        max_hops: int = 2,
    ) -> list[RetrievedMemory]:
        """4-stage selective retrieval funnel (never loads the entire graph)."""
        if not query.strip():
            return []

        if include_history is None:
            include_history = await detect_history_intent(query, self.model)

        today = datetime.now(timezone.utc).date()
        now = datetime.now(timezone.utc)
        scored: dict[str, tuple[dict[str, Any], float, int]] = {}

        def _record(row: dict[str, Any], relevance: float, hop: int):
            rel_id = row["id"]
            prev = scored.get(rel_id)
            if prev is None:
                scored[rel_id] = (row, relevance, hop)
            else:
                scored[rel_id] = (prev[0], max(prev[1], relevance), min(prev[2], hop))

        active_filter = "" if include_history else f"AND {_ACTIVE_FACT} "

        # Stage 1: pinned core profile (up to 5).
        rows, _, _ = await self.db.driver.execute_query(
            "MATCH (s:Entity {user_id: $user_id})-[r:REL {user_id: $user_id}]->"
            "(o:Entity {user_id: $user_id}) "
            f"WHERE r.pinned = true {active_filter}"
            "RETURN r.id AS id, r.relation AS relation, r.fact AS fact, "
            "s.name AS subject_name, o.name AS object_name, "
            "coalesce(r.pinned, false) AS pinned, "
            "coalesce(r.memory_kind, 'permanent') AS memory_kind, "
            "coalesce(r.importance, 0.7) AS importance, "
            "coalesce(r.mention_count, 1) AS mention_count, "
            "r.valid_from AS valid_from, r.valid_to AS valid_to, "
            "r.expires_at AS expires_at, r.last_seen_at AS last_seen_at, "
            "r.episode_id AS episode_id "
            "ORDER BY r.importance DESC, r.last_seen_at DESC LIMIT 5",
            user_id=user_id,
            today=today,
            database_=self.db.database,
        )
        for row in rows:
            _record(dict(row), 1.0, 0)

        # Stage 2: fuse independent lexical and vector ranks for facts and entities.
        vector, = await self._embed([query])
        escaped_query = escape_lucene(query)
        entity_lexical = []
        fact_lexical = []
        fact_projection = (
            "WITH r, score, startNode(r) AS s, endNode(r) AS o "
            "RETURN r.id AS id, r.relation AS relation, r.fact AS fact, "
            "s.name AS subject_name, o.name AS object_name, "
            "coalesce(r.pinned, false) AS pinned, "
            "coalesce(r.memory_kind, 'permanent') AS memory_kind, "
            "coalesce(r.importance, 0.7) AS importance, "
            "coalesce(r.mention_count, 1) AS mention_count, "
            "r.valid_from AS valid_from, r.valid_to AS valid_to, "
            "r.expires_at AS expires_at, r.last_seen_at AS last_seen_at, "
            "r.episode_id AS episode_id, score "
            "ORDER BY score DESC, id LIMIT 15"
        )
        if escaped_query:
            entity_lexical, _, _ = await self.db.driver.execute_query(
                "CYPHER 25 "
                "MATCH (node:Entity) "
                "SEARCH node IN (FULLTEXT INDEX ltm_entity_search FOR $q LIMIT 25) "
                "SCORE AS score "
                "WHERE node.user_id = $user_id "
                "RETURN node.id AS id, score ORDER BY score DESC, id LIMIT 5",
                q=escaped_query,
                user_id=user_id,
                database_=self.db.database,
            )
            fact_lexical, _, _ = await self.db.driver.execute_query(
                "CYPHER 25 "
                "MATCH ()-[r:REL]->() "
                "SEARCH r IN (FULLTEXT INDEX ltm_rel_fact_search FOR $q LIMIT 50) "
                "SCORE AS score "
                f"WHERE r.user_id = $user_id {active_filter}"
                + fact_projection,
                q=escaped_query,
                user_id=user_id,
                today=today,
                database_=self.db.database,
            )

        entity_vector, _, _ = await self.db.driver.execute_query(
            "CYPHER 25 "
            "MATCH (node:Entity) "
            "SEARCH node IN (VECTOR INDEX ltm_entity_embedding FOR $vec LIMIT 25) "
            "SCORE AS score "
            "WHERE node.user_id = $user_id "
            "RETURN node.id AS id, score ORDER BY score DESC, id LIMIT 5",
            vec=vector,
            user_id=user_id,
            database_=self.db.database,
        )
        fact_vector, _, _ = await self.db.driver.execute_query(
            "CYPHER 25 "
            "MATCH ()-[r:REL]->() "
            "SEARCH r IN (VECTOR INDEX ltm_rel_fact_embedding FOR $vec "
            "WHERE r.user_id = $user_id LIMIT 50) SCORE AS score "
            f"WHERE r.user_id = $user_id {active_filter}"
            + fact_projection,
            vec=vector,
            user_id=user_id,
            today=today,
            database_=self.db.database,
        )
        seed_scores = _rrf_scores(entity_lexical, entity_vector)
        fact_scores = _rrf_scores(fact_lexical, fact_vector)
        for row in (*fact_lexical, *fact_vector):
            _record(dict(row), fact_scores[row["id"]], 0)

        # Stage 3: capped 1-2 hop graph expansion from seed entities.
        frontier = dict(seed_scores)
        visited: set[str] = set()
        for hop in range(1, max(1, max_hops) + 1):
            if not frontier:
                break
            seed_ids = [eid for eid in frontier if eid not in visited]
            if not seed_ids:
                break
            visited.update(seed_ids)
            next_frontier: dict[str, float] = {}

            hop_rows, _, _ = await self.db.driver.execute_query(
                "MATCH (seed:Entity {user_id: $user_id})-[r:REL {user_id: $user_id}]-"
                "(other:Entity {user_id: $user_id}) "
                "WHERE seed.id IN $seed_ids "
                f"{active_filter}"
                "WITH DISTINCT r, seed.id AS seed_id, other.id AS other_id, "
                "startNode(r) AS s, endNode(r) AS o "
                "RETURN r.id AS id, r.relation AS relation, r.fact AS fact, "
                "s.name AS subject_name, o.name AS object_name, "
                "coalesce(r.pinned, false) AS pinned, "
                "coalesce(r.memory_kind, 'permanent') AS memory_kind, "
                "coalesce(r.importance, 0.7) AS importance, "
                "coalesce(r.mention_count, 1) AS mention_count, "
                "r.valid_from AS valid_from, r.valid_to AS valid_to, "
                "r.expires_at AS expires_at, r.last_seen_at AS last_seen_at, "
                "r.episode_id AS episode_id, seed_id, other_id "
                "ORDER BY importance DESC, last_seen_at DESC "
                "LIMIT $limit",
                user_id=user_id,
                seed_ids=seed_ids,
                today=today,
                limit=20 * len(seed_ids),
                database_=self.db.database,
            )
            for row in hop_rows:
                rel_score = frontier.get(row["seed_id"], 0.5)
                _record(dict(row), rel_score, hop)
                other_id = row["other_id"]
                if other_id != user_id and other_id not in visited:
                    next_frontier[other_id] = max(
                        next_frontier.get(other_id, 0.0),
                        rel_score * 0.75,
                    )

            frontier = next_frontier

        # Stage 4: score, deduplicate, and enforce top_k + token budget.
        ranked: list[RetrievedMemory] = []
        for row, relevance, hop in scored.values():
            hop_bonus = {0: 1.0, 1: 0.7}.get(hop, 0.4)
            last_seen = _to_native_datetime(row.get("last_seen_at"))
            age_days = max(0.0, (now - last_seen).total_seconds() / 86400.0) if last_seen else 30.0
            recency = 1.0 / (1.0 + age_days / 30.0)
            reinforcement = min(
                1.0,
                math.log1p(row.get("mention_count", 1)) / math.log1p(10),
            )
            importance = float(row.get("importance", 0.7))
            total = (
                0.45 * relevance
                + 0.25 * hop_bonus
                + 0.15 * importance
                + 0.10 * recency
                + 0.05 * reinforcement
            )
            if row.get("pinned"):
                total += 0.2

            ranked.append(
                RetrievedMemory(
                    id=row["id"],
                    relation=row["relation"],
                    fact=row["fact"],
                    subject_name=row["subject_name"],
                    object_name=row["object_name"],
                    score=round(total, 4),
                    hop=hop,
                    pinned=bool(row.get("pinned", False)),
                    memory_kind=row.get("memory_kind", "permanent"),
                    importance=importance,
                    mention_count=int(row.get("mention_count", 1)),
                    valid_from=_to_native_date(row.get("valid_from")),
                    valid_to=_to_native_date(row.get("valid_to")),
                    expires_at=_to_native_date(row.get("expires_at")),
                    last_seen_at=last_seen,
                    episode_id=row.get("episode_id"),
                )
            )

        ranked.sort(key=lambda m: (m.pinned, m.score), reverse=True)
        selected: list[RetrievedMemory] = []
        used_tokens = 0
        for item in ranked:
            cost = approximate_tokens(item.fact) + 6
            if len(selected) >= top_k:
                break
            if token_budget is not None and selected and used_tokens + cost > token_budget:
                break
            selected.append(item)
            used_tokens += cost

        return selected

    async def list_memories(
        self,
        user_id: str,
        *,
        include_inactive: bool = False,
    ) -> list[dict[str, Any]]:
        status_filter = "" if include_inactive else f"WHERE {_ACTIVE_FACT} "
        rows, _, _ = await self.db.driver.execute_query(
            "MATCH (s:Entity {user_id: $user_id})-[r:REL {user_id: $user_id}]->"
            "(o:Entity {user_id: $user_id}) "
            f"{status_filter}"
            "RETURN r.id AS id, s.name AS subject, r.relation AS relation, "
            "o.name AS object, r.fact AS fact, r.pinned AS pinned, "
            "r.memory_kind AS memory_kind, r.valid_from AS valid_from, "
            "r.valid_to AS valid_to, r.expires_at AS expires_at, "
            "r.mention_count AS mention_count, r.episode_id AS episode_id "
            "ORDER BY r.last_seen_at DESC",
            user_id=user_id,
            today=datetime.now(timezone.utc).date(),
            database_=self.db.database,
        )
        return [
            {
                **dict(row),
                "valid_from": (
                    d.isoformat() if (d := _to_native_date(row["valid_from"])) else None
                ),
                "valid_to": (
                    d.isoformat() if (d := _to_native_date(row["valid_to"])) else None
                ),
                "expires_at": (
                    d.isoformat() if (d := _to_native_date(row["expires_at"])) else None
                ),
            }
            for row in rows
        ]

    async def list_entities(self, user_id: str) -> list[dict[str, Any]]:
        """List entity IDs and names for one user's graph."""
        rows, _, _ = await self.db.driver.execute_query(
            "MATCH (e:Entity {user_id: $user_id}) "
            "RETURN e.id AS id, e.name AS name, e.type AS type, coalesce(e.aliases, []) AS aliases "
            "ORDER BY type, name, id",
            user_id=user_id,
            database_=self.db.database,
            routing_=RoutingControl.READ,
        )
        return [dict(row) for row in rows]

    async def rename_entity(self, user_id: str, entity_id: str, name: str) -> bool:
        """Rename an entity while preserving its ID, relationships, and old names."""
        name = name.strip()
        if not name:
            raise ValueError("The entity name must contain text")
        if entity_id == user_id:
            raise ValueError("The user root name comes from the message's user_name")

        rows, _, _ = await self.db.driver.execute_query(
            "MATCH (e:Entity {id: $id, user_id: $user_id}) RETURN e.type AS type",
            id=entity_id,
            user_id=user_id,
            database_=self.db.database,
        )
        if not rows:
            return False

        entity_type = rows[0]["type"]
        embedding, = await self._embed([f"{name} ({entity_type})"])

        async def _rename(tx):
            cursor = await tx.run(
                "MATCH (e:Entity {id: $id, user_id: $user_id, type: $type}) "
                "SET e.updated_at = $now RETURN e.name AS name, e.aliases AS aliases",
                id=entity_id,
                user_id=user_id,
                type=entity_type,
                now=datetime.now(timezone.utc),
            )
            current = await cursor.single()
            if current is None:
                return False

            aliases, alias_text = alias_fields(name, (current["name"], *(current["aliases"] or [])))
            await tx.run(
                "MATCH (e:Entity {id: $id, user_id: $user_id}) "
                "SET e.name = $name, e.aliases = $aliases, e.alias_text = $alias_text, e.embedding = $embedding",
                id=entity_id,
                user_id=user_id,
                name=name,
                aliases=aliases,
                alias_text=alias_text,
                embedding=embedding,
            )
            return True

        async with self.db.driver.session(database=self.db.database) as session:
            return await session.execute_write(_rename)

    async def forget_fact(
        self,
        user_id: str,
        rel_id: str,
        *,
        hard_delete: bool = False,
    ) -> bool:
        if hard_delete:
            rows, _, _ = await self.db.driver.execute_query(
                "MATCH ()-[r:REL {id: $rel_id, user_id: $user_id}]->() "
                "DELETE r RETURN count(*) AS deleted",
                rel_id=rel_id,
                user_id=user_id,
                database_=self.db.database,
            )
            return bool(rows and rows[0]["deleted"] > 0)

        today = datetime.now(timezone.utc).date()
        rows, _, _ = await self.db.driver.execute_query(
            "MATCH ()-[r:REL {id: $rel_id, user_id: $user_id}]->() "
            "SET r.valid_to = coalesce(r.valid_to, $today) RETURN r.id AS id",
            rel_id=rel_id,
            user_id=user_id,
            today=today,
            database_=self.db.database,
        )
        return bool(rows)

    async def forget_entity(self, user_id: str, entity_id: str) -> bool:
        if entity_id == user_id:
            raise ValueError("Refusing to delete the user root entity")

        rows, _, _ = await self.db.driver.execute_query(
            "MATCH (e:Entity {id: $entity_id, user_id: $user_id}) "
            "DETACH DELETE e RETURN count(*) AS deleted",
            entity_id=entity_id,
            user_id=user_id,
            database_=self.db.database,
        )
        return bool(rows and rows[0]["deleted"] > 0)

    async def merge_entities(
        self,
        user_id: str,
        source_id: str,
        target_id: str,
    ) -> bool:
        if source_id == target_id:
            return True
        if source_id == user_id:
            raise ValueError("Cannot merge the user root entity into another entity")

        async def _merge(tx):
            cursor = await tx.run(
                "MATCH (src:Entity {id: $src, user_id: $user_id}), "
                "(dst:Entity {id: $dst, user_id: $user_id}) "
                "RETURN src.name AS src_name, coalesce(src.aliases, []) AS src_aliases, "
                "dst.name AS dst_name, coalesce(dst.aliases, []) AS dst_aliases",
                src=source_id,
                dst=target_id,
                user_id=user_id,
            )
            row = await cursor.single()
            if row is None:
                return False

            aliases, alias_text = alias_fields(
                row["dst_name"],
                (*row["dst_aliases"], row["src_name"], *row["src_aliases"]),
            )
            await tx.run(
                "MATCH (dst:Entity {id: $dst, user_id: $user_id}) "
                "SET dst.aliases = $aliases, dst.alias_text = $alias_text, "
                "dst.updated_at = $now",
                dst=target_id,
                user_id=user_id,
                aliases=aliases,
                alias_text=alias_text,
                now=datetime.now(timezone.utc),
            )
            await tx.run(
                "MATCH (src:Entity {id: $src, user_id: $user_id})-[r:REL {user_id: $user_id}]->"
                "(other:Entity {user_id: $user_id}), "
                "(dst:Entity {id: $dst, user_id: $user_id}) "
                "WHERE other.id <> $dst "
                "WITH dst, other, r, properties(r) AS props "
                "DELETE r "
                "CREATE (dst)-[copy:REL]->(other) SET copy = props",
                src=source_id,
                dst=target_id,
                user_id=user_id,
            )
            await tx.run(
                "MATCH (other:Entity {user_id: $user_id})-[r:REL {user_id: $user_id}]->"
                "(src:Entity {id: $src, user_id: $user_id}), "
                "(dst:Entity {id: $dst, user_id: $user_id}) "
                "WHERE other.id <> $dst "
                "WITH dst, other, r, properties(r) AS props "
                "DELETE r "
                "CREATE (other)-[copy:REL]->(dst) SET copy = props",
                src=source_id,
                dst=target_id,
                user_id=user_id,
            )
            await tx.run(
                "MATCH (ep:Episode {user_id: $user_id})-[:MENTIONS]->"
                "(src:Entity {id: $src, user_id: $user_id}), "
                "(dst:Entity {id: $dst, user_id: $user_id}) "
                "MERGE (ep)-[:MENTIONS]->(dst)",
                src=source_id,
                dst=target_id,
                user_id=user_id,
            )
            await tx.run(
                "MATCH (src:Entity {id: $src, user_id: $user_id}) DETACH DELETE src",
                src=source_id,
                user_id=user_id,
            )
            return True

        async with self.db.driver.session(database=self.db.database) as session:
            return await session.execute_write(_merge)

    async def cleanup_expired(self, user_id: str) -> int:
        today = datetime.now(timezone.utc).date()
        rows, _, _ = await self.db.driver.execute_query(
            "MATCH ()-[r:REL {user_id: $user_id}]->() "
            "WHERE r.valid_to IS NULL AND r.expires_at IS NOT NULL "
            "AND r.expires_at < $today "
            "SET r.valid_to = r.expires_at "
            "RETURN count(r) AS expired",
            user_id=user_id,
            today=today,
            database_=self.db.database,
        )
        return int(rows[0]["expired"]) if rows else 0


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--recall", help="Retrieve relevant memories for this query")
    action.add_argument("--list", action="store_true", help="List active memories")
    action.add_argument("--list-skipped", action="store_true", help="List skipped message IDs and reasons")
    action.add_argument("--list-entities", action="store_true", help="List entity IDs, names, and aliases")
    action.add_argument("--update-entity", metavar="ENTITY_ID", help="Rename an entity using --name")
    action.add_argument(
        "--merge-entities", nargs=2, metavar=("SOURCE_ID", "TARGET_ID"),
        help="Merge the source entity into the target",
    )
    action.add_argument("--delete-entity", metavar="ENTITY_ID", help="Delete an entity and its relationships")
    action.add_argument("--forget-fact", metavar="FACT_ID", help="Mark a fact inactive and keep its history")
    action.add_argument("--delete-fact", metavar="FACT_ID", help="Permanently delete a fact relationship")
    action.add_argument("--cleanup-expired", action="store_true", help="Mark expired facts inactive")
    parser.add_argument(
        "--user-id", default=os.getenv("LTM_USER_ID"),
        help="User ID for the selected action (defaults to the LTM_USER_ID environment variable)",
    )
    parser.add_argument("--include-inactive", action="store_true", help="Include historical facts with --list")
    parser.add_argument("--name", help="New name for --update-entity")
    args = parser.parse_args()

    has_action = any((
        args.recall is not None,
        args.list,
        args.list_skipped,
        args.list_entities,
        args.update_entity is not None,
        args.merge_entities,
        args.delete_entity is not None,
        args.forget_fact is not None,
        args.delete_fact is not None,
        args.cleanup_expired,
    ))
    if has_action and (not args.user_id or not args.user_id.strip()):
        parser.error("--user-id is required for the selected action unless LTM_USER_ID is set")
    if args.include_inactive and not args.list:
        parser.error("--include-inactive requires --list")
    if args.update_entity is not None:
        if not args.name or not args.name.strip():
            parser.error("--update-entity requires --name with a nonblank value")
    elif args.name is not None:
        parser.error("--name requires --update-entity")
    if args.merge_entities and args.merge_entities[0] == args.merge_entities[1]:
        parser.error("--merge-entities requires two different entity IDs")

    async with MemoryDatabase(MemoryConfig.load()) as db:
        store = LTMStore(db, embedder=configured_embedder)
        if args.recall is not None:
            memories = await store.retrieve(args.user_id, args.recall)
            print(format_context(memories) or "(no relevant memories)")
            return
        if not has_action:
            message = Message.model_validate_json(sys.stdin.read())
            result = await store.ingest(message)
            print(result.model_dump_json(indent=2))
            return

        user_id = args.user_id
        try:
            if args.list:
                output = await store.list_memories(user_id, include_inactive=args.include_inactive)
            elif args.list_skipped:
                output = [item.model_dump() for item in await store.list_skipped_messages(user_id)]
            elif args.list_entities:
                output = await store.list_entities(user_id)
            elif args.update_entity is not None:
                output = {"updated": await store.rename_entity(user_id, args.update_entity, args.name)}
            elif args.merge_entities:
                output = {"merged": await store.merge_entities(user_id, *args.merge_entities)}
            elif args.delete_entity is not None:
                output = {"deleted": await store.forget_entity(user_id, args.delete_entity)}
            elif args.forget_fact is not None:
                output = {"forgotten": await store.forget_fact(user_id, args.forget_fact)}
            elif args.delete_fact is not None:
                output = {"deleted": await store.forget_fact(user_id, args.delete_fact, hard_delete=True)}
            else:
                output = {"expired": await store.cleanup_expired(user_id)}
        except ValueError as error:
            parser.exit(1, f"{error}\n")
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
