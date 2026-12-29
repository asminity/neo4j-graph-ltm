# Neo4j Graph LTM (`neo4j-graph-ltm`)

A simple, maintainable Long-Term Memory (LTM) for chatbots built on **Neo4j**. Instead of complex multi-layer ontologies or hardcoded English regex parsers, it uses **2 node types, 2 relationship types, LLM-backed extraction & reconciliation, alias resolution, and selective retrieval**.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    EP["Episode (raw message)"] -->|MENTIONS| U["Entity: Asmit (type: user)"]
    EP -->|MENTIONS| L["Entity: Lamit (type: project)"]
    EP -->|MENTIONS| P["Entity: PostgreSQL (type: tech)"]
    EP -->|MENTIONS| I["Entity: IIIT Nagpur (type: org)"]

    U -->|"REL: DEVELOPS"| L
    L -->|"REL: USES"| P
    U -->|"REL: STUDIES_AT"| I
```

- **2 Node Types:** `:Entity` and `:Episode` (the user is just an `:Entity` with `id = user_id` and `type = "user"`).
- **2 Relationship Types:** `:REL` (the memory lives directly on the edge) and `:MENTIONS` (provenance linking raw messages to entities).
- **3 Constraints Total:** `ltm_entity_id`, `ltm_episode_id`, `ltm_rel_id` — no per-predicate schema migrations when the LLM introduces a new relation.
- **No Hardcoded Domain Regexes:** extraction, quote/directness understanding, alias matching, history-intent detection, and conflict reconciliation are all driven by the LLM behind minimal language-independent checks.
- **History Without Overwriting:** changed or retracted memories set `valid_to` (and `superseded_by` on updates) instead of deleting data.

> **Neo4j Browser tip:** By default, Neo4j Browser displays the relationship type (`REL`) on arrows. Click any `REL` arrow (or the `REL` badge) and change **Caption** from `<type>` to **`relation`** (or **`fact`**) to see `LIVES_IN`, `DEVELOPS`, `USES`, etc. directly on the graph.

---

## 2. Graph Schema

### Node: `:Entity`
Represents the user, people, places, organizations, projects, technologies, sports, events, goals, and preferences.

```json
{
  "id": "ent_9a82f...",
  "user_id": "user_asmit",
  "name": "Indian Institute of Information Technology Nagpur",
  "type": "organization",
  "aliases": ["indian institute of information technology nagpur", "iiit nagpur", "iiitn"],
  "alias_text": "indian institute of information technology nagpur | iiit nagpur | iiitn",
  "embedding": [0.012, -0.041, "..."],
  "created_at": "2026-12-26T00:00:00Z",
  "updated_at": "2026-12-26T00:00:00Z"
}
```

### Node: `:Episode`
Stores each original user message for **idempotent retries** and **provenance**.

```json
{
  "id": "ep_f31c0...",
  "user_id": "user_asmit",
  "conversation_id": "demo_chat_01",
  "source_id": "msg_003",
  "content": "I am currently building Lamit using FastAPI, LangGraph, and PostgreSQL.",
  "occurred_at": "2026-12-18T00:00:00+00:00",
  "created_at": "2026-12-26T00:00:05Z"
}
```

### Edge: `(:Entity)-[:REL]->(:Entity)`
Stores the atomic memory directly on the edge.

```json
{
  "id": "rel_71b2d...",
  "user_id": "user_asmit",
  "relation": "STUDIES_AT",
  "fact": "Asmit studies at Indian Institute of Information Technology Nagpur for B.Tech.",
  "evidence": "I joined Indian Institute of Information Technology Nagpur for my B.Tech.",
  "confidence": 0.96,
  "importance": 0.9,
  "pinned": true,
  "memory_kind": "permanent",
  "valid_from": "2026-12-17",
  "valid_to": null,
  "expires_at": null,
  "mention_count": 1,
  "first_seen_at": "2026-12-26T00:00:00Z",
  "last_seen_at": "2026-12-26T00:00:00Z",
  "episode_id": "ep_b2751...",
  "superseded_by": null
}
```

### Edge: `(:Episode)-[:MENTIONS]->(:Entity)`
Links each ingested message to the entities mentioned in it.

### Constraints & Indexes ([ltm_schema.py](src/neo4j_graph_ltm/ltm_schema.py))
- **Uniqueness constraints (3):** `ltm_entity_id`, `ltm_episode_id`, `ltm_rel_id`
- **Range indexes:** `ltm_entity_owner_type_name`, `ltm_entity_owner`, `ltm_episode_owner_time`, `ltm_rel_owner_active`
- **Full-text indexes:** `ltm_entity_search` (`name`, `alias_text`) and `ltm_rel_fact_search` (`fact`)
- **Vector indexes:** `ltm_entity_embedding` on entity embeddings and `ltm_rel_fact_embedding` on embeddings of saved fact text. Both use cosine similarity.

All search queries use **Cypher 25 `SEARCH`** syntax (tested on Neo4j `2026.11.0`, zero deprecation warnings). Every read and write is strictly scoped by `user_id`.

---

## 3. Ingestion Pipeline (Write Path)

```mermaid
flowchart TD
    A["New user message"] --> B{"Episode ID exists?"}
    B -- Yes --> C["Return replayed (idempotent)"]
    B -- No --> D{"Empty / whitespace?"}
    D -- Yes --> E["Skip (empty)"]
    D -- No --> F["1. LLM extracts entities + facts"]
    F --> G["2. Minimal grounding checks"]
    G --> H["3. 3-step entity resolution"]
    H --> I["4. Fetch active REL edges on touched entities"]
    I --> J["5. Reconcile: ADD / NOOP / UPDATE / INVALIDATE"]
    J --> K["6. Single Neo4j write transaction"]
```

- **Minimal language-independent grounding (`ground_facts()`):** keeps claims where `is_direct_fact = true`, `polarity != "uncertain"`, `confidence >= min_confidence` (default `0.7`), and `evidence` matches the message (exact normalized substring, or ordered token subsequence so shortened list quotes like `"using PostgreSQL"` still pass while fabricated words are rejected).
- **Soft prompt hints only:** `SUGGESTED_RELATIONS` and `SINGLE_VALUE_HINTS` in `ltm_extractor.py` guide the LLM's naming and update consistency, but code never rejects open-ended relation names.
- **Non-blocking chat writes:** call `store.ingest_background(message)` after replying to the user to add **0 ms** to chat response latency.

---

## 4. Duplicate Messages, Entity Aliases & Updates

### A. Exact same message retried
Each message gets a deterministic `episode_id = uuid5(user_id, conversation_id, source_id)`. If it already exists with matching content and timestamp, `ingest()` returns `status="replayed"` immediately — **no LLM call, no duplicate edges**. Reusing a `source_id` with different content raises a `ValueError`.

### B. Same entity under different names (`IIITN`, `IIIT Nagpur`, full name)
Entities go through a **3-step resolution waterfall** (stopping at the first hit):

| Step | Mechanism | Catches |
| --- | --- | --- |
| **1. Exact alias lookup** | Checks normalized `name` and `aliases` array in Neo4j | Repeat mentions of already-known names/aliases |
| **2. Candidate search** | Combines full-text (`ltm_entity_search`), acronym matching (`acronym_of()`), and vector search (`ltm_entity_embedding`) | Full names, abbreviations, and acronyms like `IIITN` |
| **3. LLM confirmation** | Asks `confirm_entity_match()` whether the mention matches a candidate or is new (guarded by `confidence >= 0.75` and valid candidate ID) | Safely merges true aliases while avoiding false merges (e.g. `IIIT Nagpur` vs `IIIT Hyderabad`) |

When matched, the new alias is appended to `aliases` and `alias_text` so future mentions hit Step 1 immediately.

### C. Repeated, changed, or stopped facts
After entity resolution, `decide_memory_actions()` compares new facts against active `:REL` edges touching those entities:

| Action | Example | Graph Effect |
| --- | --- | --- |
| **`ADD`** | *"Lamit uses PostgreSQL."* | Creates a new `:REL` edge |
| **`NOOP`** | *"Still studying at IIIT Nagpur."* | No duplicate edge; bumps `mention_count` and `last_seen_at` |
| **`UPDATE`** | *"I moved from Vadodara to Pune."* | Sets `valid_to` + `superseded_by` on old `LIVES_IN → Vadodara`, creates new `LIVES_IN → Pune` |
| **`INVALIDATE`** | *"I stopped playing BGMI."* | Sets `valid_to` on active `PLAYS → BGMI` |

*(If no active edges touch the resolved entities, reconciliation skips the extra LLM call automatically.)*

---

## 5. Selective Memory Retrieval (Read Path)

Instead of passing the entire graph to the LLM, `store.retrieve()` runs a **4-stage funnel** capped by `top_k` (default `10`) and `token_budget` (default `None`):

```mermaid
flowchart LR
    Q["User query"] --> H["History intent (explicit param or LLM)"]
    H --> P["Stage 1: Pinned core facts (LIMIT 5)"]
    H --> S["Stage 2: Lexical and vector ranks fused with RRF"]
    S --> E["Stage 3: Capped 1-2 hop expansion"]
    P --> R["Stage 4: Deduplicate, score & cap"]
    E --> R
    R --> O["Compact bullet list -> System Prompt"]
```

1. **Pinned core profile:** always loads up to `5` active `pinned = true` facts (ordered by `importance DESC, last_seen_at DESC`), gives them a `+0.2` score boost, and sorts them first.
2. **Hybrid search:** run full-text and vector searches for both facts and entities. Fuse each pair of ranked lists with Reciprocal Rank Fusion (RRF), using `1 / (60 + rank)` per match. The theoretical two-list maximum scales to 1.0 for the final relevance term.
3. **1–2 hop graph expansion:** walks active, non-expired `:REL` edges from seed entities (`LIMIT 20` per seed), avoiding rebounding back through the user root node.
   - Example: asking *"What database should I use for my project?"* finds `Lamit` and expands 1 hop to retrieve `Lamit is being built using PostgreSQL.`
4. **Score & format:** deduplicates by `rel.id`, ranks by:
   ```text
   score = 0.45 * relevance       // fused lexical and vector ranks
         + 0.25 * hop_proximity   // 1.0 direct, 0.7 1-hop, 0.4 2-hop
         + 0.15 * importance
         + 0.10 * recency_decay
         + 0.05 * reinforcement   // log1p(mention_count)
         + (0.20 if pinned else 0)
   ```
   and formats as plain bullets without IDs or raw JSON:
   ```text
   Relevant things you remember about the user:
   - [pinned | since 2026-12-21] Asmit lives in Pune.
   - [pinned | since 2026-12-17] Asmit studies at Indian Institute of Information Technology Nagpur for B.Tech.
   - [since 2026-12-18] The user is currently building Lamit.
   - [since 2026-12-18] Lamit is being built using PostgreSQL.
   ```

### History queries (*"Where did I live before?"*)
- Pass `include_history=True` / `False` directly for zero extra LLM calls, or leave `include_history=None` to call `detect_history_intent()` (works in any language).
- When `include_history=True`, the `valid_to IS NULL` and `expires_at` filters are lifted and ended facts appear tagged `[past: ended YYYY-MM-DD]`.

---

## 6. Integrating Into a Chatbot

| Moment | Call | Purpose |
| --- | --- | --- |
| **Before replying** | `store.retrieve(user_id, text)` | Injects relevant context into the system prompt |
| **During replying (tool calls)** | `list_memories`, `forget_fact`, `forget_entity`, `merge_entities` | Handles *"what do you remember about me?"*, *"forget X"*, *"A and B are the same"* |
| **After replying** | `store.ingest_background(message)` | Stores new facts / updates off the response path (skip on turns where a memory tool ran) |
| **Scheduled / cron** | `store.cleanup_expired(user_id)` | Marks expired `temporary` facts inactive |

> Always inject `user_id` from your authenticated server session — never let the LLM choose or pass `user_id`.

---

## 7. Setup & Usage

### Requirements
- Python 3.12+ (unit tests run on Python 3.12 and 3.14)
- Neo4j `2026.11+` (uses Cypher 25 `SEARCH`)
- OpenAI-compatible Chat Completions endpoint supporting strict JSON Schema

### 1. Install the package
```powershell
python -m pip install -e .
```

For a regular, non-editable install, run `python -m pip install .`. Import the store with `from neo4j_graph_ltm.ltm_store import LTMStore`.

### 2. Configure `.env`

If you do not have a `.env` yet, copy the [sample](.env.sample) from the repository root. The package reads `.env` from your current working directory. Environment variables take precedence.

```powershell
Copy-Item .env.sample .env
```

Fill in your Neo4j credentials and configure an OpenAI-compatible Chat Completions endpoint that supports strict JSON Schema output. A task uses the shared `OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY` unless you set all three of its task-specific overrides. For hybrid search, set `OPENAI_EMBEDDING_MODEL` and match `OPENAI_EMBEDDING_DIMENSIONS` to the model's output. If the embedding service uses a separate endpoint or key, set `OPENAI_EMBEDDING_BASE_URL` and `OPENAI_EMBEDDING_API_KEY`; otherwise they fall back to the shared settings.

| Task | Base URL | Model name | API key | Response schema |
| --- | --- | --- | --- | --- |
| Extract facts | `LTM_EXTRACTION_BASE_URL` | `LTM_EXTRACTION_MODEL` | `LTM_EXTRACTION_API_KEY` | `ExtractionResult` |
| Match entity names | `LTM_ALIAS_BASE_URL` | `LTM_ALIAS_MODEL` | `LTM_ALIAS_API_KEY` | `AliasMatchDecision` |
| Decide how to update facts | `LTM_RECONCILE_BASE_URL` | `LTM_RECONCILE_MODEL` | `LTM_RECONCILE_API_KEY` | `ReconcileResult` |
| Decide whether to retrieve historical facts | `LTM_HISTORY_BASE_URL` | `LTM_HISTORY_MODEL` | `LTM_HISTORY_API_KEY` | `HistoryIntentDecision` |
| Run the offline baseline evaluation | `LTM_BASELINE_BASE_URL` | `LTM_BASELINE_MODEL` | `LTM_BASELINE_API_KEY` | `ExtractionResult` |

For example, these settings switch only fact extraction to a local endpoint:

```env
LTM_EXTRACTION_BASE_URL=http://127.0.0.1:8000/v1
LTM_EXTRACTION_MODEL=your-extraction-model
LTM_EXTRACTION_API_KEY=your-extraction-api-key
```

The extraction endpoint receives `message`, `occurred_at`, and `speaker` and returns the full `ExtractionResult` schema. When comparing benchmark runs, record any task-specific settings alongside the results. The bundled evaluation adapter reports the shared model in `run.json`.

### 3. Apply the Neo4j schema
```powershell
python -m neo4j_graph_ltm.ltm_schema
```

For an existing database, backfill missing embeddings for each user that needs semantic recall. The command sends that user's saved fact text and entity names to the configured embedding endpoint in batches. It can be rerun after an interruption.

```powershell
python -m neo4j_graph_ltm.ltm_schema --backfill-user user_asmit
```

Use the same embedding model and dimensions for writes, queries, and backfills. Changing the model later requires re-embedding stored content and rebuilding any vector index whose dimensions change.

### 4. Add and recall a message interactively

Run these commands from the repository root.

```powershell
python -m neo4j_graph_ltm.message_commands.ingest_message
python -m neo4j_graph_ltm.message_commands.retrieve_message
```

Ingestion prompts for the user ID, user name, conversation ID, message ID, timestamp, and message text. Press Enter at the message ID prompt to generate an ID and at the timestamp prompt to use the current UTC time. If you supply a timestamp, include its timezone, for example `2026-12-29T14:30:00+05:30`.

Recall prompts for the user ID and question. Use the same user ID you entered during ingestion. Both commands also accept the message or question as a quoted positional argument.

### 5. Use the CLI directly
```powershell
# Ingest a single JSON message
@'
{
  "user_id": "user_asmit",
  "user_name": "Asmit",
  "conversation_id": "chat_1",
  "source_id": "msg_001",
  "occurred_at": "2026-12-26T00:00:00+05:30",
  "content": "I study at IIITN and I am building Lamit using FastAPI and PostgreSQL."
}
'@ | python -m neo4j_graph_ltm.ltm_store

# Retrieve relevant memories
python -m neo4j_graph_ltm.ltm_store --user-id user_asmit --recall "What database should I use for my project?"

# List active memories
python -m neo4j_graph_ltm.ltm_store --user-id user_asmit --list
```

### 6. Run tests
```powershell
python -m unittest -v
```
Live Neo4j integration tests automatically skip if Neo4j is unreachable.

---

## 8. Project Structure

| File | Responsibility |
| --- | --- |
| [ltm_models.py](src/neo4j_graph_ltm/ltm_models.py) | Pydantic models and normalization, acronym, alias, Lucene, and token helpers |
| [ltm_schema.py](src/neo4j_graph_ltm/ltm_schema.py) | Neo4j uniqueness constraints, lookup, full-text, and vector indexes |
| [ltm_extractor.py](src/neo4j_graph_ltm/ltm_extractor.py) | LLM extraction, quote grounding, alias confirmation, history-intent detection, and `ADD`/`NOOP`/`UPDATE`/`INVALIDATE` reconciliation |
| [ltm_store.py](src/neo4j_graph_ltm/ltm_store.py) | `LTMStore` (ingest, background ingest, 4-stage retrieval, `format_context`, hygiene API, CLI) |
| [message_commands/ingest_message.py](src/neo4j_graph_ltm/message_commands/ingest_message.py) | Prompt for user and message details, then store the message |
| [message_commands/retrieve_message.py](src/neo4j_graph_ltm/message_commands/retrieve_message.py) | Prompt for a user ID and question, then recall relevant facts |
| [memory_config.py](src/neo4j_graph_ltm/memory_config.py) | `.env` / environment loaders (`ModelConfig`, `MemoryConfig`, `EmbeddingConfig`) |
| [memory_db.py](src/neo4j_graph_ltm/memory_db.py) | Async Neo4j driver wrapper |
| [test_ltm.py](test_ltm.py) | Unit tests and live Neo4j integration tests |

---

## 9. Roadmap (Not Yet Implemented)
- **Entity summaries:** lazily generate a 1–2 sentence `summary` on `:Entity` nodes after ~5 new facts to replace many small edges in tight prompt budgets.
- **Tool-calling chat demo:** runnable CLI chatbot wiring `retrieve()`, `ingest_background()`, and the hygiene tools end to end.
- **Periodic maintenance job:** scheduled duplicate-entity review and orphan cleanup across users.

## License

Released under the [MIT License](LICENSE).
