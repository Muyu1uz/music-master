from __future__ import annotations

from typing import Any

from agents_platform_sdk.contracts import (
    AgentEventType,
    AgentManifest,
    AgentMessage,
    AgentResponse,
    AgentRuntimeKind,
    Capability,
    PermissionSet,
)
from agents_platform_sdk.runtime import BaseAgent
from agents_platform_sdk.server import create_agent_app


class WorkerAgent(BaseAgent):
    async def invoke(self, message: AgentMessage) -> AgentResponse:
        task = str(message.payload.get("task") or "")
        result = {
            "task": task,
            "result": f"worker completed: {task}",
            "caller_agent_id": message.metadata.get("caller_agent_id"),
            "parent_run_id": message.metadata.get("parent_run_id"),
        }
        return AgentResponse(
            run_id=message.run_id,
            trace_id=message.trace_id,
            session_id=message.session_id,
            output=result,
        )

    async def stream(self, message: AgentMessage):
        yield self._event(message, 1, AgentEventType.STARTED, {"agent_id": self.manifest.agent_id})
        if await self.cancellation_store.is_cancelled(message.run_id):
            yield self._event(message, 2, AgentEventType.CANCELLED)
            return
        yield self._event(message, 2, AgentEventType.THINKING, {"text": "worker preparing task"})
        result = await self.invoke(message)
        yield self._event(message, 3, AgentEventType.MESSAGE_DELTA, {"delta": result.output["result"]})
        yield self._event(message, 4, AgentEventType.COMPLETED, result.output)


def create_worker_manifest(endpoint: str | None = "http://localhost:8011") -> AgentManifest:
    return AgentManifest(
        agent_id="worker-agent",
        version="0.1.0",
        name="Worker Agent",
        description="Executes concrete subtasks for planner-agent.",
        runtime=AgentRuntimeKind.CUSTOM,
        endpoint=endpoint,
        capabilities=[Capability(name="execute_task", description="Run a single planned task.")],
        input_schema={
            "type": "object",
            "properties": {"task": {"type": "string"}},
            "required": ["task"],
        },
        output_schema={
            "type": "object",
            "properties": {"result": {"type": "string"}},
            "required": ["result"],
        },
        permissions=PermissionSet(scopes=["agent:invoke"], allowed_agents=[], allowed_tools=[]),
    )


def create_worker_agent(endpoint: str | None = "http://localhost:8011") -> WorkerAgent:
    return WorkerAgent(create_worker_manifest(endpoint))


app = create_agent_app(create_worker_agent())
