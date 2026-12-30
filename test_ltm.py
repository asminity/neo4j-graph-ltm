import json
import unittest
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from openai.lib._pydantic import to_strict_json_schema

from neo4j_graph_ltm.ltm_extractor import (
    confirm_entity_match,
    decide_memory_actions,
    detect_history_intent,
    extract,
    ground_facts,
)
from neo4j_graph_ltm.ltm_models import (
    AliasMatchDecision,
    ExtractedEntity,
    ExtractedFact,
    ExtractionResult,
    HistoryIntentDecision,
    Message,
    ReconcileResult,
    RetrievedMemory,
    acronym_of,
    alias_fields,
    escape_lucene,
    normalize_text,
)
from neo4j_graph_ltm.ltm_schema import apply_schema
from neo4j_graph_ltm.ltm_store import LTMStore, format_context
from neo4j_graph_ltm.memory_config import (
    ConfigurationError, EmbeddingConfig, MemoryConfig, ModelConfig,
)
from neo4j_graph_ltm.memory_db import MemoryDatabase
from neo4j_graph_ltm.message_commands import ingest_message


def make_message(content: str, owner: str = "user_test", source: str = "msg_1") -> Message:
    return Message(
        user_id=owner,
        user_name="Asmit",
        conversation_id="conv_1",
        source_id=source,
        occurred_at=datetime(2026, 12, 26, 0, 0, tzinfo=timezone.utc),
        content=content,
    )


class UnitTests(unittest.IsolatedAsyncioTestCase):
    def test_ingest_cli_generates_or_reuses_conversation_id(self):
        for supplied_id in ("", "existing-conversation"):
            with self.subTest(supplied_id=supplied_id):
                answers = ["user_test", "Asmit", supplied_id, "msg_1", "", "I live in Vadodara."]
                with (
                    patch("sys.argv", ["ingest_message"]),
                    patch("builtins.input", side_effect=answers),
                    patch.object(ingest_message, "ingest", new_callable=AsyncMock) as submit,
                ):
                    ingest_message.main()

                submit.assert_awaited_once()
                message, = submit.await_args.args
                if supplied_id:
                    self.assertEqual(message.conversation_id, supplied_id)
                else:
                    self.assertRegex(message.conversation_id, r"^conv_[0-9a-f]{32}$")

    async def test_find_unsaved_messages_checks_distinct_ids_in_one_read(self):
        saved = make_message("Stored message")
        other_owner = saved.model_copy(update={"user_id": "another_owner"})
        other_conversation = saved.model_copy(update={"conversation_id": "conv_2"})

        async def find_saved(_, *, candidates, **kwargs):
            self.assertEqual(len(candidates), 3)
            self.assertEqual(len({item["id"] for item in candidates}), 3)
            self.assertTrue(all(item.keys() == {"id", "user_id"} for item in candidates))
            return ([
                {
                    "id": item["id"],
                    "status": "saved" if index == 1 else "never_submitted",
                    "skipped_reason": None,
                }
                for index, item in enumerate(candidates)
            ], None, None)

        query = AsyncMock(side_effect=find_saved)
        db = SimpleNamespace(driver=SimpleNamespace(execute_query=query), database=None)
        store = LTMStore(db, model=AsyncMock(), embedder=AsyncMock())

        self.assertEqual(await store.find_unsaved_messages([]), [])
        query.assert_not_awaited()
        messages = iter([other_owner, saved, other_conversation, other_owner])
        self.assertEqual(
            await store.find_unsaved_messages(messages),
            [other_owner, other_conversation, other_owner],
        )
        query.assert_awaited_once()
        store.model.assert_not_awaited()
        store.embedder.assert_not_awaited()

    async def test_hybrid_retrieval_fuses_fact_ranks(self):
        def fact(fact_id, score):
            return {
                "id": fact_id,
                "fact": fact_id,
                "relation": "USES",
                "subject_name": "Lamit",
                "object_name": "PostgreSQL",
                "score": score,
            }

        execute_query = AsyncMock(side_effect=[
            ([], None, None),
            ([], None, None),
            ([fact("lexical only", 100), fact("both", 0.2)], None, None),
            ([], None, None),
            ([fact("vector only", 0.9), fact("both", 0.8)], None, None),
        ])
        db = SimpleNamespace(driver=SimpleNamespace(execute_query=execute_query), database=None)
        embedder = AsyncMock(return_value=[[1.0, 0.0]])
        store = LTMStore(db, embedder=embedder)
        results = await store.retrieve("user_test", "Lamit database", include_history=False)

        embedder.assert_awaited_once_with(["Lamit database"])
        self.assertEqual(results[0].id, "both")
        self.assertCountEqual([item.id for item in results[1:]], ["lexical only", "vector only"])
        self.assertEqual(results[1].score, results[2].score)
        vector_query = execute_query.await_args_list[-1]
        self.assertIn("VECTOR INDEX ltm_rel_fact_embedding", vector_query.args[0])
        self.assertIn("r.valid_to IS NULL", vector_query.args[0])
        self.assertEqual(vector_query.kwargs["user_id"], "user_test")

    async def test_each_memory_task_selects_its_own_model(self):
        responses = [
            {"should_store": False, "entities": [], "facts": []},
            {"matched_entity_id": "college", "confidence": 0.99},
            {"actions": [{"fact_index": 0, "action": "NOOP", "target_rel_id": "rel_1"}]},
            {"include_history": True},
        ]
        fact = ExtractedFact(
            subject="USER", relation="STUDIES_AT", object="IIIT Nagpur",
            fact="Asmit studies at IIIT Nagpur.", evidence="I study at IIIT Nagpur.",
        )
        existing = {
            "id": "rel_1", "subject_id": "user", "relation": fact.relation,
            "object_id": "college", "fact": fact.fact,
        }
        with patch("neo4j_graph_ltm.ltm_extractor.configured_model", new_callable=AsyncMock) as caller:
            caller.side_effect = [json.dumps(response) for response in responses]
            self.assertFalse((await extract(make_message("Hello."))).should_store)
            self.assertEqual(await confirm_entity_match(
                ExtractedEntity(name="IIITN", type="organization"),
                [{"id": "college", "name": "IIIT Nagpur", "type": "organization"}],
            ), "college")
            self.assertEqual(await decide_memory_actions(
                [(fact, "user", "college")], [existing],
            ), [("NOOP", "rel_1")])
            self.assertTrue(await detect_history_intent("Where did I live before?"))
        self.assertEqual(
            [call.kwargs["prefix"] for call in caller.await_args_list],
            ["LTM_EXTRACTION", "LTM_ALIAS", "LTM_RECONCILE", "LTM_HISTORY"],
        )

    def test_task_model_override_and_fallback(self):
        settings = {
            "OPENAI_BASE_URL": "https://default.example/v1",
            "OPENAI_MODEL": "general-model",
            "OPENAI_API_KEY": "general-key",
            "LTM_ALIAS_BASE_URL": "https://alias.example/v1",
            "LTM_ALIAS_MODEL": "alias-model",
            "LTM_ALIAS_API_KEY": "alias-key",
            "LTM_HISTORY_MODEL": "incomplete-history-model",
        }
        with patch("neo4j_graph_ltm.memory_config._load_env", return_value=settings):
            self.assertEqual(ModelConfig.load(prefix="LTM_ALIAS"), ModelConfig(
                "https://alias.example/v1", "alias-model", "alias-key",
            ))
            self.assertEqual(ModelConfig.load(prefix="LTM_RECONCILE"), ModelConfig.load())
            with self.assertRaisesRegex(ConfigurationError, "LTM_HISTORY_BASE_URL"):
                ModelConfig.load(prefix="LTM_HISTORY")

    def test_strict_json_schemas_build_cleanly(self):
        for model in (
            ExtractionResult,
            AliasMatchDecision,
            ReconcileResult,
            HistoryIntentDecision,
        ):
            schema = to_strict_json_schema(model)
            self.assertEqual(schema["type"], "object")
            self.assertFalse(schema["additionalProperties"])

    async def test_detect_history_intent(self):
        yes_model = AsyncMock(return_value=json.dumps({"include_history": True}))
        no_model = AsyncMock(return_value=json.dumps({"include_history": False}))
        self.assertTrue(await detect_history_intent("pehle kaha rehta tha?", yes_model))
        self.assertFalse(await detect_history_intent("What database do I use?", no_model))

    def test_text_helpers(self):
        self.assertEqual(
            acronym_of("Indian Institute of Information Technology Nagpur"),
            "iiitn",
        )
        self.assertEqual(acronym_of("IIITN"), "")
        self.assertEqual(normalize_text("  IIIT   Nagpur "), "iiit nagpur")
        aliases, alias_text = alias_fields("IIIT Nagpur", ["IIITN", "iiit nagpur"])
        self.assertEqual(aliases, ["iiit nagpur", "iiitn"])
        self.assertEqual(alias_text, "iiit nagpur | iiitn")
        self.assertIn(r"\(", escape_lucene("Atlas (east)"))

    def test_grounding_checks(self):
        msg = make_message("I live in Pune. Maybe I visit Mars.")
        result = ExtractionResult(
            should_store=True,
            facts=(
                ExtractedFact(
                    subject="USER",
                    relation="LIVES_IN",
                    object="Pune",
                    fact="Asmit lives in Pune",
                    evidence="I live in Pune",
                    confidence=0.95,
                    is_direct_fact=True,
                ),
                ExtractedFact(
                    subject="USER",
                    relation="VISITS",
                    object="Mars",
                    fact="Asmit visits Mars",
                    evidence="Maybe I visit Mars",
                    confidence=0.9,
                    is_direct_fact=False,
                ),
                ExtractedFact(
                    subject="USER",
                    relation="WORKS_AT",
                    object="Ghost Corp",
                    fact="Asmit works at Ghost Corp",
                    evidence="not actually in message",
                    confidence=0.99,
                    is_direct_fact=True,
                ),
                ExtractedFact(
                    subject="USER",
                    relation="LIKES",
                    object="Tea",
                    fact="Asmit likes tea",
                    evidence="I live in Pune",
                    confidence=0.4,
                    is_direct_fact=True,
                ),
            ),
        )
        kept = ground_facts(result, msg, min_confidence=0.7)
        self.assertEqual([f.object for f in kept], ["Pune"])

        list_msg = make_message(
            "I am currently building Lamit using FastAPI, LangGraph, and PostgreSQL."
        )
        list_result = ExtractionResult(
            should_store=True,
            facts=(
                ExtractedFact(
                    subject="Lamit",
                    relation="USES",
                    object="LangGraph",
                    fact="Lamit uses LangGraph",
                    evidence="using LangGraph",
                ),
                ExtractedFact(
                    subject="Lamit",
                    relation="USES",
                    object="PostgreSQL",
                    fact="Lamit uses PostgreSQL",
                    evidence="using PostgreSQL",
                ),
                ExtractedFact(
                    subject="Lamit",
                    relation="USES",
                    object="MongoDB",
                    fact="Lamit uses MongoDB",
                    evidence="using MongoDB",
                ),
            ),
        )
        self.assertEqual(
            [f.object for f in ground_facts(list_result, list_msg)],
            ["LangGraph", "PostgreSQL"],
        )

    def test_format_context(self):
        memories = [
            RetrievedMemory(
                id="rel_1",
                relation="LIVES_IN",
                fact="Asmit lives in Pune",
                subject_name="Asmit",
                object_name="Pune",
                score=0.9,
                pinned=True,
                valid_from=date(2026, 12, 25),
            ),
            RetrievedMemory(
                id="rel_2",
                relation="LIVES_IN",
                fact="Asmit lived in Vadodara",
                subject_name="Asmit",
                object_name="Vadodara",
                score=0.5,
                valid_to=date(2026, 12, 25),
            ),
        ]
        rendered = format_context(memories)
        self.assertIn("[pinned | since 2026-12-25] Asmit lives in Pune", rendered)
        self.assertIn("[past: ended 2026-12-25] Asmit lived in Vadodara", rendered)
        self.assertNotIn("rel_1", rendered)

    async def test_extract_and_alias_confirmation_guard(self):
        msg = make_message("I study at IIITN.")
        fake_extract = json.dumps({
            "should_store": True,
            "entities": [{"name": "IIITN", "type": "organization", "aliases": []}],
            "facts": [{
                "subject": "USER",
                "relation": "STUDIES_AT",
                "object": "IIITN",
                "fact": "Asmit studies at IIITN",
                "evidence": "I study at IIITN",
                "confidence": 0.96,
            }],
        })
        result = await extract(msg, AsyncMock(return_value=fake_extract))
        self.assertEqual(result.facts[0].relation, "STUDIES_AT")

        mention = ExtractedEntity(name="IIITN", type="organization")
        candidates = [{"id": "ent_1", "name": "IIIT Nagpur", "type": "organization"}]
        bad_id = AsyncMock(return_value=json.dumps({"matched_entity_id": "ent_999", "confidence": 0.99}))
        self.assertIsNone(await confirm_entity_match(mention, candidates, bad_id))

        low_conf = AsyncMock(return_value=json.dumps({"matched_entity_id": "ent_1", "confidence": 0.5}))
        self.assertIsNone(await confirm_entity_match(mention, candidates, low_conf))

        good = AsyncMock(return_value=json.dumps({"matched_entity_id": "ent_1", "confidence": 0.95}))
        self.assertEqual(await confirm_entity_match(mention, candidates, good), "ent_1")

    async def test_reconcile_fallback(self):
        fact = ExtractedFact(
            subject="USER",
            relation="USES",
            object="PostgreSQL",
            fact="Asmit uses PostgreSQL",
            evidence="uses PostgreSQL",
        )
        actions = await decide_memory_actions([(fact, "u", "pg")], [], None)
        self.assertEqual(actions, [("ADD", None)])


class Neo4jIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.owner = f"ltm_test_{uuid4().hex}"
        self.db = MemoryDatabase(MemoryConfig.load())
        try:
            await self.db.check()
        except Exception:
            await self.db.close()
            self.skipTest("Neo4j is not reachable at the configured NEO4J_URI")

        self.addAsyncCleanup(self.db.close)
        self.addAsyncCleanup(
            self.db.driver.execute_query,
            "MATCH (n) WHERE n.user_id = $owner DETACH DELETE n",
            owner=self.owner,
            database_=self.db.database,
        )
        try:
            self.embedding_dimensions = EmbeddingConfig.load().dimensions
        except ConfigurationError:
            self.embedding_dimensions = 1536
        await apply_schema(self.db, embedding_dimensions=self.embedding_dimensions)

    async def embed(self, texts):
        return [[1.0, *([0.0] * (self.embedding_dimensions - 1))] for _ in texts]

    async def test_alias_resolution_and_idempotency(self):
        skip_retry_message = True

        async def fake_model(prompt, payload, schema):
            data = json.loads(payload)
            if schema is ExtractionResult:
                if data["message"] == "Simulated provider failure":
                    raise RuntimeError("Simulated provider failure")
                if data["message"] == "I study at IIIT Nagpur (retry test)" and skip_retry_message:
                    return json.dumps({"should_store": False})
                if "Indian Institute" in data["message"]:
                    name = "Indian Institute of Information Technology Nagpur"
                elif "IIIT Nagpur" in data["message"]:
                    name = "IIIT Nagpur"
                else:
                    name = "IIITN"
                return json.dumps({
                    "should_store": True,
                    "entities": [{"name": name, "type": "organization", "aliases": []}],
                    "facts": [{
                        "subject": "USER",
                        "relation": "STUDIES_AT",
                        "object": name,
                        "fact": f"Asmit studies at {name}",
                        "evidence": data["message"],
                        "pinned": True,
                    }],
                })
            if schema is AliasMatchDecision:
                cand_id = data["candidates"][0]["id"]
                return json.dumps({"matched_entity_id": cand_id, "confidence": 0.95})
            if schema is ReconcileResult:
                rel_id = data["existing_memories"][0]["id"]
                return json.dumps({
                    "actions": [{"fact_index": 0, "action": "NOOP", "target_rel_id": rel_id}]
                })
            raise AssertionError(f"Unexpected schema: {schema}")

        store = LTMStore(self.db, model=fake_model, embedder=self.embed)
        m1 = make_message("I joined Indian Institute of Information Technology Nagpur", self.owner, "s1")
        m2 = make_message("I study at IIIT Nagpur", self.owner, "s2")
        m3 = make_message("Hackathon at IIITN", self.owner, "s3")
        skipped = make_message("I study at IIIT Nagpur (retry test)", self.owner, "s4")
        never_ingested = make_message("I like tea", self.owner, "s5")
        failed = make_message("Simulated provider failure", self.owner, "s6")

        r1 = await store.ingest(m1)
        r1_retry = await store.ingest(m1)
        r2 = await store.ingest(m2)
        r3 = await store.ingest(m3)

        self.assertEqual((r1.status, r1.added), ("stored", 1))
        self.assertEqual(r1_retry.status, "replayed")
        self.assertEqual((r2.status, r2.noop), ("stored", 1))
        self.assertEqual((r3.status, r3.noop), ("stored", 1))
        self.assertEqual((await store.ingest(skipped)).status, "skipped")
        with self.assertRaisesRegex(RuntimeError, "Simulated provider failure"):
            await store.ingest(failed)
        states = await store.get_message_statuses([m1, skipped, never_ingested, failed])
        self.assertEqual(
            [(state.status, state.skipped_reason) for state in states],
            [("saved", None), ("skipped", "nothing_durable"),
             ("never_submitted", None), ("submitted", None)],
        )
        self.assertEqual(
            await store.find_unsaved_messages([m1, skipped, m2, never_ingested, m3]),
            [skipped, never_ingested],
        )
        recorded_skip, = await store.list_skipped_messages(self.owner)
        self.assertEqual(recorded_skip.source_id, skipped.source_id)
        self.assertEqual(recorded_skip.conversation_id, skipped.conversation_id)
        self.assertEqual(recorded_skip.skipped_reason, "nothing_durable")
        self.assertEqual(await store.list_skipped_messages(f"{self.owner}_other"), [])
        skip_retry_message = False
        retry = await store.ingest(skipped)
        self.assertEqual((retry.status, retry.episode_id), ("stored", recorded_skip.episode_id))
        state, = await store.get_message_statuses([skipped])
        self.assertEqual((state.status, state.skipped_reason), ("saved", None))
        self.assertEqual(await store.list_skipped_messages(self.owner), [])

        # Older skip records have only the generated ID and the reason.
        legacy_id = f"ep_legacy_{self.owner}"
        await self.db.driver.execute_query(
            "CREATE (:MessageSubmission {id: $id, user_id: $owner, skipped_reason: 'ungrounded'})",
            id=legacy_id,
            owner=self.owner,
            database_=self.db.database,
        )
        legacy_skip, = await store.list_skipped_messages(self.owner)
        self.assertEqual((legacy_skip.episode_id, legacy_skip.skipped_reason), (legacy_id, "ungrounded"))
        self.assertIsNone(legacy_skip.source_id)
        self.assertIsNone(legacy_skip.conversation_id)

        rows, _, _ = await self.db.driver.execute_query(
            "MATCH (e:Entity {user_id: $owner}) WHERE e.type = 'organization' "
            "RETURN e.aliases AS aliases",
            owner=self.owner,
            database_=self.db.database,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            set(rows[0]["aliases"]),
            {
                "indian institute of information technology nagpur",
                "iiit nagpur",
                "iiitn",
            },
        )

        organization, = [
            entity for entity in await store.list_entities(self.owner) if entity["type"] == "organization"
        ]
        self.assertFalse(await store.rename_entity(f"{self.owner}_other", organization["id"], "Other name"))
        self.assertTrue(await store.rename_entity(self.owner, organization["id"], "IIIT Nagpur Campus"))
        renamed, = [entity for entity in await store.list_entities(self.owner) if entity["id"] == organization["id"]]
        self.assertEqual(renamed["name"], "IIIT Nagpur Campus")
        self.assertIn("iiit nagpur", renamed["aliases"])
        facts = await store.list_memories(self.owner)
        self.assertTrue(any(fact["object"] == "IIIT Nagpur Campus" for fact in facts))

    async def test_update_invalidate_and_selective_retrieval(self):
        async def fake_model(prompt, payload, schema):
            data = json.loads(payload)
            if schema is ExtractionResult:
                msg = data["message"]
                if "Lamit" in msg:
                    return json.dumps({
                        "should_store": True,
                        "entities": [
                            {"name": "Lamit", "type": "project", "aliases": []},
                            {"name": "PostgreSQL", "type": "technology", "aliases": ["Postgres"]},
                        ],
                        "facts": [
                            {
                                "subject": "USER",
                                "relation": "DEVELOPS",
                                "object": "Lamit",
                                "fact": "Asmit is building Lamit",
                                "evidence": "building Lamit",
                            },
                            {
                                "subject": "Lamit",
                                "relation": "USES",
                                "object": "PostgreSQL",
                                "fact": "Lamit uses PostgreSQL",
                                "evidence": "PostgreSQL",
                            },
                        ],
                    })
                if "Vadodara" in msg:
                    return json.dumps({
                        "should_store": True,
                        "entities": [{"name": "Vadodara", "type": "place", "aliases": []}],
                        "facts": [{
                            "subject": "USER",
                            "relation": "LIVES_IN",
                            "object": "Vadodara",
                            "fact": "Asmit lives in Vadodara",
                            "evidence": "live in Vadodara",
                            "pinned": True,
                        }],
                    })
                return json.dumps({
                    "should_store": True,
                    "entities": [{"name": "Pune", "type": "place", "aliases": []}],
                    "facts": [{
                        "subject": "USER",
                        "relation": "LIVES_IN",
                        "object": "Pune",
                        "fact": "Asmit lives in Pune",
                        "evidence": "moved to Pune",
                        "pinned": True,
                    }],
                })
            if schema is AliasMatchDecision:
                return json.dumps({"matched_entity_id": None, "confidence": 0.0})
            if schema is HistoryIntentDecision:
                return json.dumps({"include_history": "before" in data["query"].lower()})
            if schema is ReconcileResult:
                new_facts = data["new_facts"]
                if new_facts[0]["relation"] == "LIVES_IN":
                    old = next(
                        (m for m in data["existing_memories"] if m["relation"] == "LIVES_IN"),
                        None,
                    )
                    if old:
                        return json.dumps({
                            "actions": [{
                                "fact_index": 0,
                                "action": "UPDATE",
                                "target_rel_id": old["id"],
                            }]
                        })
                return json.dumps({
                    "actions": [
                        {"fact_index": i, "action": "ADD", "target_rel_id": None}
                        for i in range(len(new_facts))
                    ]
                })
            raise AssertionError(f"Unexpected schema: {schema}")

        store = LTMStore(self.db, model=fake_model, embedder=self.embed)
        await store.ingest(make_message("I live in Vadodara", self.owner, "m1"))
        await store.ingest(make_message("I moved to Pune", self.owner, "m2"))
        await store.ingest(make_message("I am building Lamit using PostgreSQL", self.owner, "m3"))

        vectors, _, _ = await self.db.driver.execute_query(
            "MATCH ()-[r:REL {user_id: $user_id}]->() "
            "WHERE r.fact = 'Lamit uses PostgreSQL' RETURN r.embedding AS embedding",
            user_id=self.owner,
            database_=self.db.database,
        )
        self.assertEqual(len(vectors[0]["embedding"]), self.embedding_dimensions)

        current = await store.retrieve(self.owner, "What database is Lamit using?")
        facts = {m.fact for m in current}
        self.assertIn("Asmit lives in Pune", facts)
        self.assertNotIn("Asmit lives in Vadodara", facts)
        self.assertIn("Lamit uses PostgreSQL", facts)

        history = await store.retrieve(self.owner, "Where did I live before?")
        self.assertIn("Asmit lives in Vadodara", {m.fact for m in history})

        await self.db.driver.execute_query(
            "MATCH ()-[r:REL {user_id: $user_id, fact: 'Lamit uses PostgreSQL'}]->() "
            "SET r.expires_at = date('2000-01-01')",
            user_id=self.owner,
            database_=self.db.database,
        )
        active = {record["fact"] for record in await store.list_memories(self.owner)}
        all_facts = {record["fact"] for record in await store.list_memories(self.owner, include_inactive=True)}
        self.assertNotIn("Lamit uses PostgreSQL", active)
        self.assertIn("Lamit uses PostgreSQL", all_facts)


if __name__ == "__main__":
    unittest.main()
