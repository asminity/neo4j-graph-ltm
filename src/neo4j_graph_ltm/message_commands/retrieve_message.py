"""Recall relevant facts from a user's graph memory."""

import argparse
import asyncio

from ..ltm_store import LTMStore, format_context
from ..memory_config import ConfigurationError, MemoryConfig
from ..memory_db import MemoryDatabase, MemoryDatabaseError
from . import _prompt_required


async def retrieve(user_id: str, question: str):
    async with MemoryDatabase(MemoryConfig.load()) as db:
        memories = await LTMStore(db).retrieve(user_id, question)

    print(format_context(memories) or "No relevant memories found.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="The recall question. Prompts if omitted.")
    args = parser.parse_args()

    if args.question is not None and not args.question.strip():
        parser.error("Enter a question that contains text.")

    try:
        user_id = _prompt_required("User ID")
        question = args.question.strip() if args.question is not None else _prompt_required("Question")
        asyncio.run(retrieve(user_id, question))
    except (EOFError, KeyboardInterrupt):
        parser.exit(1, "\nMemory recall cancelled.\n")
    except (ConfigurationError, MemoryDatabaseError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
