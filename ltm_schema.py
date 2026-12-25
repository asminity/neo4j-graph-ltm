"""Apply the simple graph LTM schema with: python -m ltm_schema"""

import asyncio

from memory_config import EmbeddingConfig, MemoryConfig
from memory_db import MemoryDatabase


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
    for _, statement in (*CONSTRAINTS, *INDEXES):
        await db.driver.execute_query(statement, database_=db.database)

    if embedding_dimensions:
        await db.driver.execute_query(
            "CREATE VECTOR INDEX ltm_entity_embedding IF NOT EXISTS "
            "FOR (e:Entity) ON e.embedding "
            "OPTIONS {indexConfig: {"
            "`vector.dimensions`: $dims, "
            "`vector.similarity_function`: 'cosine'"
            "}}",
            dims=embedding_dimensions,
            database_=db.database,
        )


async def main():
    embedding_cfg = EmbeddingConfig.load_optional()
    dims = embedding_cfg.dimensions if embedding_cfg else None
    async with MemoryDatabase(MemoryConfig.load()) as db:
        await apply_schema(db, embedding_dimensions=dims)


if __name__ == "__main__":
    asyncio.run(main())
