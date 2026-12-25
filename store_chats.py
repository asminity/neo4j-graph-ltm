"""Simple script to load example chats into the Neo4j graph LTM."""

import asyncio
from datetime import datetime, timedelta, timezone

from ltm_models import Message
from ltm_schema import apply_schema
from ltm_store import LTMStore, format_context
from memory_config import EmbeddingConfig, MemoryConfig
from memory_db import MemoryDatabase


USER_ID = "user_asmit"
USER_NAME = "Asmit"
CONVERSATION_ID = "demo_chat_01"

SAMPLE_CHATS = [
    "My name is Asmit and I live in Vadodara.",
    "I joined Indian Institute of Information Technology Nagpur for my B.Tech.",
    "I am currently building Lamit using FastAPI, LangGraph, and PostgreSQL.",
    "My favourite sport is cricket and I play BGMI frequently.",
    "thanks!",
    "There is a hackathon at IIIT Nagpur next weekend called HCL Guvi.",
    "I actually moved from Vadodara to Pune yesterday.",
    "I have a DBMS exam tomorrow so I'm revising tonight.",
    "We got 5th rank at the HCL Guvi hackathon at IIITN.",
    "I stopped playing BGMI because I'm focusing on placements.",
]

SAMPLE_RECALL_QUERIES = [
    "What database should I use for my project?",
    "Where do I live now and where did I live before?",
    "Tell me about my college and hackathons.",
]


async def main():
    embedding_cfg = EmbeddingConfig.load_optional()
    dims = embedding_cfg.dimensions if embedding_cfg else None
    base_time = datetime.now(timezone.utc) - timedelta(days=len(SAMPLE_CHATS))

    async with MemoryDatabase(MemoryConfig.load()) as db:
        await apply_schema(db, embedding_dimensions=dims)
        store = LTMStore(db)

        print(f"Vector search enabled: {store.use_vector_search}")
        print(f"Ingesting {len(SAMPLE_CHATS)} messages for {USER_ID}...\n")

        for idx, text in enumerate(SAMPLE_CHATS, start=1):
            msg = Message(
                user_id=USER_ID,
                user_name=USER_NAME,
                conversation_id=CONVERSATION_ID,
                source_id=f"msg_{idx:03d}",
                occurred_at=base_time + timedelta(days=idx),
                content=text,
            )
            result = await store.ingest(msg)
            print(
                f"[{idx:02d}] {result.status:<8} "
                f"(+{result.added} noop={result.noop} "
                f"upd={result.updated} inv={result.invalidated}) "
                f"| {text}"
            )

        print("\n--- Active memories in Neo4j ---")
        for mem in await store.list_memories(USER_ID):
            print(f"- {mem['fact']}  ({mem['relation']})")

        print("\n--- Sample selective retrieval ---")
        for query in SAMPLE_RECALL_QUERIES:
            print(f"\nQ: {query}")
            memories = await store.retrieve(USER_ID, query)
            print(format_context(memories) or "(no relevant memories)")


if __name__ == "__main__":
    asyncio.run(main())
