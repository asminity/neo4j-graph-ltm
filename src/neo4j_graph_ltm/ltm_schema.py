"""Apply the graph schema with python -m neo4j_graph_ltm.ltm_schema."""

import argparse
import asyncio

from .ltm_extractor import configured_embedder

from .memory_config import EmbeddingConfig, MemoryConfig
from .memory_db import MemoryDatabase


CONSTRAINTS = (
    (
        "ltm_entity_id",
        "CREATE CONSTRAINT ltm_entity_id IF NOT EXISTS "
        "FOR (e:Entity) REQUIRE e.id IS UNIQUE",
    ),
    (
        "ltm_episode_id",
        "CREATE CONSTRAINT ltm_episode_id IF NOT EXISTS "
        "FOR (ep:Episode) REQUIRE ep.id IS UNIQUE",
    ),
    (
        "ltm_message_submission_id",
        "CREATE CONSTRAINT ltm_message_submission_id IF NOT EXISTS "
        "FOR (submission:MessageSubmission) REQUIRE submission.id IS UNIQUE",
    ),
    (
        "ltm_rel_id",
        "CREATE CONSTRAINT ltm_rel_id IF NOT EXISTS "
        "FOR ()-[r:REL]-() REQUIRE r.id IS UNIQUE",
    ),
)

INDEXES = (
    (
        "ltm_entity_owner_type_name",
        "CREATE INDEX ltm_entity_owner_type_name IF NOT EXISTS "
        "FOR (e:Entity) ON (e.user_id, e.type, e.name)",
    ),
    (
        "ltm_entity_owner",
        "CREATE INDEX ltm_entity_owner IF NOT EXISTS "
        "FOR (e:Entity) ON (e.user_id)",
    ),
    (
        "ltm_episode_owner_time",
        "CREATE INDEX ltm_episode_owner_time IF NOT EXISTS "
        "FOR (ep:Episode) ON (ep.user_id, ep.occurred_at)",
    ),
    (
        "ltm_message_submission_owner_reason",
        "CREATE INDEX ltm_message_submission_owner_reason IF NOT EXISTS "
        "FOR (submission:MessageSubmission) ON (submission.user_id, submission.skipped_reason)",
    ),
    (
        "ltm_rel_owner_active",
        "CREATE INDEX ltm_rel_owner_active IF NOT EXISTS "
        "FOR ()-[r:REL]-() ON (r.user_id, r.valid_to, r.relation)",
    ),
    (
        "ltm_entity_search",
        "CREATE FULLTEXT INDEX ltm_entity_search IF NOT EXISTS "
        "FOR (e:Entity) ON EACH [e.name, e.alias_text]",
    ),
    (
        "ltm_rel_fact_search",
        "CREATE FULLTEXT INDEX ltm_rel_fact_search IF NOT EXISTS "
        "FOR ()-[r:REL]-() ON EACH [r.fact]",
    ),
)


async def apply_schema(
    db: MemoryDatabase,
    *,
    embedding_dimensions: int | None = None,
):
    dimensions = (
        EmbeddingConfig.load().dimensions if embedding_dimensions is None else embedding_dimensions
    )
    for _, statement in (*CONSTRAINTS, *INDEXES):
        await db.driver.execute_query(statement, database_=db.database)

    vector_indexes = (
        "CREATE VECTOR INDEX ltm_entity_embedding IF NOT EXISTS FOR (e:Entity) ON e.embedding ",
        "CYPHER 25 CREATE VECTOR INDEX ltm_rel_fact_embedding IF NOT EXISTS "
        "FOR ()-[r:REL]-() ON (r.embedding) WITH [r.user_id] ",
    )
    for statement in vector_indexes:
        await db.driver.execute_query(
            statement + "OPTIONS {indexConfig: {"
            "`vector.dimensions`: $dims, "
            "`vector.similarity_function`: 'cosine'"
            "}}",
            dims=dimensions,
            database_=db.database,
        )
    await db.driver.execute_query("CALL db.awaitIndexes(300)", database_=db.database)


async def _backfill_embeddings(
    db: MemoryDatabase, user_id: str, config: EmbeddingConfig,
) -> int:
    """Fill missing vectors in batches so an interrupted migration can be resumed."""
    updated = 0
    for pattern, text_expression, extra_filter in (
        ("(item:Entity {user_id: $user_id})", "item.name + ' (' + item.type + ')'",
         " AND item.type <> 'user'"),
        ("()-[item:REL {user_id: $user_id}]->()", "item.fact", ""),
    ):
        while True:
            rows, _, _ = await db.driver.execute_query(
                f"MATCH {pattern} WHERE item.embedding IS NULL{extra_filter} "
                f"RETURN item.id AS id, {text_expression} AS text ORDER BY id LIMIT 100",
                user_id=user_id,
                database_=db.database,
            )
            if not rows:
                break
            vectors = await configured_embedder([row["text"] for row in rows], config=config)
            batch = [
                {"id": row["id"], "text": row["text"], "embedding": vector}
                for row, vector in zip(rows, vectors, strict=True)
            ]
            result, _, _ = await db.driver.execute_query(
                f"UNWIND $batch AS row MATCH {pattern} "
                f"WHERE item.id = row.id AND item.embedding IS NULL AND {text_expression} = row.text "
                "SET item.embedding = row.embedding RETURN count(item) AS updated",
                batch=batch,
                user_id=user_id,
                database_=db.database,
            )
            updated += result[0]["updated"]
    return updated


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backfill-user", metavar="USER_ID", help="Embed existing facts and entities for this user.")
    args = parser.parse_args()
    config = EmbeddingConfig.load()
    async with MemoryDatabase(MemoryConfig.load()) as db:
        await apply_schema(db, embedding_dimensions=config.dimensions)
        if args.backfill_user:
            count = await _backfill_embeddings(db, args.backfill_user, config)
            print(f"Backfilled {count} embeddings.")


if __name__ == "__main__":
    asyncio.run(main())
