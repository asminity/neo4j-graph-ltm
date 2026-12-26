"""Recall relevant facts from Asmit's graph memory."""

import argparse
import asyncio

from ltm_store import LTMStore, format_context
from memory_config import ConfigurationError, MemoryConfig
from memory_db import MemoryDatabase, MemoryDatabaseError


async def retrieve(question: str):
    async with MemoryDatabase(MemoryConfig.load()) as db:
        memories = await LTMStore(db).retrieve("user_asmit", question)

    print(format_context(memories) or "No relevant memories found.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="The question to recall memories for, in quotes.")
    args = parser.parse_args()

    question = args.question.strip()
    if not question:
        parser.error("Enter a question that contains text.")

    try:
        asyncio.run(retrieve(question))
    except (ConfigurationError, MemoryDatabaseError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
