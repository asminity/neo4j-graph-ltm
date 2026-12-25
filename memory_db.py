import asyncio
import logging
from uuid import uuid4

from neo4j import AsyncGraphDatabase, RoutingControl
from neo4j.exceptions import DriverError, Neo4jError

from memory_config import ConfigurationError, MemoryConfig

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

    async def _query(self, operation, query, parameters=None, *, read=False):
        try:
            records, _, _ = await self.driver.execute_query(
                query,
                parameters_=parameters,
                database_=self.database,
                routing_=RoutingControl.READ if read else RoutingControl.WRITE,
            )
        except (DriverError, Neo4jError) as exc:
            logger.error("Neo4j %s failed (%s)", operation, type(exc).__name__)
            raise MemoryDatabaseError(
                f"Neo4j {operation} failed ({type(exc).__name__})"
            ) from exc

        return records

    async def check(self):
        records = await self._query(
            "connectivity check",
            "RETURN 1 AS ok",
            read=True,
        )
        if not records or records[0]["ok"] != 1:
            raise MemoryDatabaseError("Unexpected response to connectivity check")

        logger.info("Neo4j connectivity check passed")

    async def create(self, text: str) -> str:
        memory_id = str(uuid4())
        await self._query(
            "create",
            "CREATE (:ChatbotMemory {id: $id, text: $text})",
            {"id": memory_id, "text": text},
        )
        return memory_id

    async def read(self, memory_id: str) -> str | None:
        rows = await self._query(
            "read",
            "MATCH (m:ChatbotMemory {id: $id}) RETURN m.text AS text",
            {"id": memory_id},
            read=True,
        )
        return rows[0]["text"] if rows else None

    async def update(self, memory_id: str, text: str) -> bool:
        rows = await self._query(
            "update",
            "MATCH (m:ChatbotMemory {id: $id}) SET m.text = $text RETURN m.id",
            {"id": memory_id, "text": text},
        )
        return bool(rows)

    async def delete(self, memory_id: str) -> bool:
        rows = await self._query(
            "delete",
            "MATCH (m:ChatbotMemory {id: $id}) DELETE m RETURN count(*) AS deleted",
            {"id": memory_id},
        )
        return rows[0]["deleted"] > 0


async def main():
    async with MemoryDatabase(MemoryConfig.load()) as db:
        await db.check()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(main())
    except (ConfigurationError, MemoryDatabaseError) as error:
        raise SystemExit(str(error)) from None
