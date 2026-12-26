"""Add one chat message to Asmit's existing graph memory."""

import argparse
import asyncio
from datetime import datetime, timezone
from uuid import uuid4

from ltm_models import Message
from ltm_store import LTMStore
from memory_config import ConfigurationError, MemoryConfig
from memory_db import MemoryDatabase, MemoryDatabaseError


async def ingest(content: str):
    message = Message(
        user_id="user_asmit",
        user_name="Asmit",
        conversation_id="manual_chat",
        source_id=f"msg_{uuid4().hex}",
        occurred_at=datetime.now(timezone.utc),
        content=content,
    )

    async with MemoryDatabase(MemoryConfig.load()) as db:
        result = await LTMStore(db).ingest(message)

    print(f"User ID: {message.user_id}")
    print(f"Message ID: {message.source_id}")
    print(result.model_dump_json(indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", help="The message to add, in quotes.")
    args = parser.parse_args()

    content = args.message.strip()
    if not content:
        parser.error("Enter a message that contains text.")

    try:
        asyncio.run(ingest(content))
    except (ConfigurationError, MemoryDatabaseError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
