# Chatbot Graph LTM

A simple Neo4j Long-Term Memory (LTM) using **2 node types** (`:Entity`, `:Episode`) and **2 relationship types** (`:REL`, `:MENTIONS`).

- **No hardcoded domain regexes** — extraction, alias confirmation, and conflict reconciliation are handled by the LLM behind minimal language-independent checks.
- **User is an `:Entity`** with `id = user_id` and `type = "user"`.
- **Facts live directly on `:REL` edges** with `valid_from`, `valid_to`, `expires_at`, `mention_count`, `pinned`, `importance`, and `episode_id`.
- **3-step entity resolution** merges aliases like `IIITN`, `IIIT Nagpur`, and `Indian Institute of Information Technology Nagpur` into one node.
- **4-stage selective retrieval** loads pinned facts + full-text/vector seeds + capped 1–2 hop expansion instead of passing the entire graph.

## Setup

1. Configure `.env`:
   - Required: `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY`
   - Optional: `NEO4J_DATABASE`, `OPENAI_EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` (default `1536`), `OPENAI_EMBEDDING_BASE_URL`, `OPENAI_EMBEDDING_API_KEY`
2. Apply schema (3 constraints + lookup, full-text, and optional vector indexes):
   ```powershell
   python -m ltm_schema
   ```

## Usage

Ingest a message:
```powershell
@'
{
  "user_id": "user_asmit",
  "user_name": "Asmit",
  "conversation_id": "chat_1",
  "source_id": "msg_001",
  "occurred_at": "2026-12-26T00:00:00+05:30",
  "content": "I study at IIITN and I am building Lamit using FastAPI and PostgreSQL."
}
'@ | python -m ltm_store
```

Recall relevant memories:
```powershell
python -m ltm_store --user-id user_asmit --recall "What database should I use for my project?"
```

List active memories:
```powershell
python -m ltm_store --user-id user_asmit --list
```

## Files

- `ltm_models.py` — Pydantic models and normalization/acronym/Lucene helpers.
- `ltm_schema.py` — Neo4j constraints and indexes.
- `ltm_extractor.py` — LLM extraction, grounding, alias confirmation, history-intent detection, and `ADD`/`NOOP`/`UPDATE`/`INVALIDATE` reconciliation.
- `ltm_store.py` — `LTMStore` (ingest, background ingest, 4-stage retrieval, merge/forget/cleanup API, CLI).
- `memory_config.py` / `memory_db.py` — Config loading (with optional `EmbeddingConfig`) and async Neo4j driver wrapper.
- `test_ltm.py` — Unit tests and Neo4j integration tests (auto-skip when Neo4j isn't reachable).

## Tests

```powershell
python -m unittest -v
```
