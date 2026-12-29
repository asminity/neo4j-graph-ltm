import asyncio
import logging

from neo4j import AsyncGraphDatabase, RoutingControl
from neo4j.exceptions import DriverError, Neo4jError

from .memory_config import ConfigurationError, MemoryConfig

logger = logging.getLogger(__name__)


class MemoryDatabaseError(RuntimeError):
    pass


class MemoryDatabase:
    """Share one instance across tasks on the same event loop."""

    def __init__(self, config: MemoryConfig):
        self.database = config.database

        try:
            self.driver = AsyncGraphDatabase.driver(
                config.uri,
                auth=(config.user, config.password),
                connection_timeout=5,
                max_transaction_retry_time=10,
            )
        except (DriverError, ValueError) as exc:
            raise ConfigurationError("Check NEO4J_URI in the memory configuration") from exc

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()

    async def close(self):
        await self.driver.close()

    async def check(self):
        try:
            records, _, _ = await self.driver.execute_query(
                "RETURN 1 AS ok",
                database_=self.database,
                routing_=RoutingControl.READ,
            )
        except (DriverError, Neo4jError) as exc:
            logger.error("Neo4j connectivity check failed (%s)", type(exc).__name__)
            raise MemoryDatabaseError(
                f"Neo4j connectivity check failed ({type(exc).__name__})"
            ) from exc
        if not records or records[0]["ok"] != 1:
            raise MemoryDatabaseError("Unexpected response to connectivity check")

        logger.info("Neo4j connectivity check passed")


async def main():
    async with MemoryDatabase(MemoryConfig.load()) as db:
        await db.check()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(main())
    except (ConfigurationError, MemoryDatabaseError) as error:
        raise SystemExit(str(error)) from None
