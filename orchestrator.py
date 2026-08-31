"""Lazily compiles a StateGraph with an AsyncPostgresSaver checkpointer."""
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import StateGraph

import config


class OrchestratorManager:
    def __init__(self, graph: StateGraph):
        self._graph = graph
        self._orchestrator = None
        self._checkpointer_cm = None

    async def get(self):
        if self._orchestrator is None:
            self._checkpointer_cm = AsyncPostgresSaver.from_conn_string(config.DATABASE_URL)
            checkpointer = await self._checkpointer_cm.__aenter__()
            await checkpointer.setup()
            self._orchestrator = self._graph.compile(checkpointer=checkpointer)
        return self._orchestrator

    async def close(self) -> None:
        """Tears down the checkpointer. No-op if the orchestrator was never built."""
        if self._checkpointer_cm is not None:
            await self._checkpointer_cm.__aexit__(None, None, None)
            self._checkpointer_cm = None
            self._orchestrator = None
