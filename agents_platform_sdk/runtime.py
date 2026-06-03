from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Awaitable, Callable

from agents_platform_sdk.contracts import (
    AgentEvent,
    AgentEventType,
    AgentManifest,
    AgentMessage,
    AgentResponse,
    HealthResponse,
)


class InMemoryCancellationStore:
    def __init__(self) -> None:
        self._cancelled: set[str] = set()
        self._lock = asyncio.Lock()

    async def cancel(self, run_id: str) -> None:
        async with self._lock:
            self._cancelled.add(run_id)

    async def is_cancelled(self, run_id: str) -> bool:
        async with self._lock:
            return run_id in self._cancelled


class BaseAgent(ABC):
    def __init__(
        self,
        manifest: AgentManifest,
        cancellation_store: InMemoryCancellationStore | None = None,
    ) -> None:
        self.manifest = manifest
        self.cancellation_store = cancellation_store or InMemoryCancellationStore()

    @abstractmethod
    async def invoke(self, message: AgentMessage) -> AgentResponse:
        raise NotImplementedError

    async def stream(self, message: AgentMessage) -> AsyncIterator[AgentEvent]:
        sequence = 1
        yield self._event(message, sequence, AgentEventType.STARTED)
        sequence += 1
        response = await self.invoke(message)
        if response.error:
            yield self._event(
                message,
                sequence,
                AgentEventType.FAILED,
                {"error": response.error.model_dump(mode="json")},
            )
            return
        yield self._event(message, sequence, AgentEventType.COMPLETED, response.output)

    async def cancel(self, run_id: str) -> None:
        await self.cancellation_store.cancel(run_id)

    async def health(self) -> HealthResponse:
        return HealthResponse(status="ok", agent_id=self.manifest.agent_id)

    def _event(
        self,
        message: AgentMessage,
        sequence: int,
        event_type: AgentEventType,
        payload: dict[str, Any] | None = None,
    ) -> AgentEvent:
        return AgentEvent(
            sequence=sequence,
            run_id=message.run_id,
            trace_id=message.trace_id,
            session_id=message.session_id,
            type=event_type,
            payload=payload or {},
        )


class CallableAgent(BaseAgent):
    def __init__(
        self,
        manifest: AgentManifest,
        handler: Callable[[AgentMessage], Awaitable[dict[str, Any]]],
        cancellation_store: InMemoryCancellationStore | None = None,
    ) -> None:
        super().__init__(manifest, cancellation_store)
        self._handler = handler

    async def invoke(self, message: AgentMessage) -> AgentResponse:
        output = await self._handler(message)
        return AgentResponse(
            run_id=message.run_id,
            trace_id=message.trace_id,
            session_id=message.session_id,
            output=output,
        )


class LangGraphRuntime(BaseAgent):
    def __init__(
        self,
        manifest: AgentManifest,
        graph: Any,
        cancellation_store: InMemoryCancellationStore | None = None,
    ) -> None:
        super().__init__(manifest, cancellation_store)
        self.graph = graph

    async def invoke(self, message: AgentMessage) -> AgentResponse:
        config = {"configurable": {"thread_id": message.session_id}}
        if hasattr(self.graph, "ainvoke"):
            output = await self.graph.ainvoke(message.payload, config=config)
        else:
            output = self.graph.invoke(message.payload, config=config)
        return AgentResponse(
            run_id=message.run_id,
            trace_id=message.trace_id,
            session_id=message.session_id,
            output=output if isinstance(output, dict) else {"result": output},
        )


class DeepAgentRuntime(LangGraphRuntime):
    @classmethod
    def from_prompt(
        cls,
        manifest: AgentManifest,
        instructions: str,
        tools: list[Any] | None = None,
        model: Any | None = None,
        cancellation_store: InMemoryCancellationStore | None = None,
    ) -> "DeepAgentRuntime":
        try:
            from deepagents import create_deep_agent
        except ImportError as exc:
            raise RuntimeError(
                "deepagents is not installed. Install agents-platform[runtime] to use DeepAgentRuntime."
            ) from exc

        graph = create_deep_agent(
            tools=tools or [],
            instructions=instructions,
            model=model,
        )
        return cls(manifest, graph, cancellation_store)
