"""Add one chat message to a user's graph memory."""

import argparse
import asyncio
from datetime import datetime, timezone
from uuid import uuid4

from ..ltm_models import Message
from ..ltm_store import LTMStore
from ..memory_config import ConfigurationError, MemoryConfig
from ..memory_db import MemoryDatabase, MemoryDatabaseError
from . import _prompt_required


async def ingest(message: Message):
    async with MemoryDatabase(MemoryConfig.load()) as db:
        result = await LTMStore(db).ingest(message)

    print(f"User ID: {message.user_id}")
    print(f"Conversation ID: {message.conversation_id}")
    print(f"Message ID: {message.source_id}")
    print(result.model_dump_json(indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", nargs="?", help="The message to add. Prompts if omitted.")
    args = parser.parse_args()

    if args.message is not None and not args.message.strip():
        parser.error("Enter a message that contains text.")

    try:
        user_id = _prompt_required("User ID")
        user_name = _prompt_required("User name")
        conversation_id = (
            input("Conversation ID [Enter for a new conversation]: ").strip()
            or f"conv_{uuid4().hex}"
        )
        source_id = input("Message ID [Enter to generate]: ").strip() or f"msg_{uuid4().hex}"
        timestamp = input("Message time [ISO 8601 with timezone, Enter for current UTC]: ").strip()
        if timestamp:
            try:
                occurred_at = datetime.fromisoformat(timestamp)
            except ValueError:
                parser.error("Enter an ISO 8601 timestamp, for example 2026-12-29T14:30:00+05:30.")
            if occurred_at.tzinfo is None:
                parser.error("Include a timezone offset or Z in the message timestamp.")
        else:
            occurred_at = datetime.now(timezone.utc)
        content = args.message if args.message is not None else _prompt_required("Message")
        message = Message(
            user_id=user_id,
            user_name=user_name,
            conversation_id=conversation_id,
            source_id=source_id,
            occurred_at=occurred_at,
            content=content,
        )
        asyncio.run(ingest(message))
    except (EOFError, KeyboardInterrupt):
        parser.exit(1, "\nMessage ingestion cancelled.\n")
    except (ConfigurationError, MemoryDatabaseError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
