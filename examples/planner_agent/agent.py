from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

import httpx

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


class PlannerAgent(BaseAgent):
    def __init__(
        self,
        manifest: AgentManifest,
        gateway_url: str = "http://localhost:8000",
        gateway_token: str | None = None,
    ) -> None:
        super().__init__(manifest)
        self.gateway_url = gateway_url.rstrip("/")
        self.gateway_token = gateway_token

    async def invoke(self, message: AgentMessage) -> AgentResponse:
        goal = str(message.payload.get("goal") or message.payload.get("task") or "")
        worker_output = await self._call_worker(message, goal)
        return AgentResponse(
            run_id=message.run_id,
            trace_id=message.trace_id,
            session_id=message.session_id,
            output={
                "goal": goal,
                "plan": [f"delegate to worker-agent: {goal}"],
                "worker": worker_output,
            },
        )

    async def stream(self, message: AgentMessage):
        yield self._event(message, 1, AgentEventType.STARTED, {"agent_id": self.manifest.agent_id})
        if await self.cancellation_store.is_cancelled(message.run_id):
            yield self._event(message, 2, AgentEventType.CANCELLED)
            return
        goal = str(message.payload.get("goal") or message.payload.get("task") or "")
        yield self._event(message, 2, AgentEventType.THINKING, {"text": "planning task"})
        yield self._event(
            message,
            3,
            AgentEventType.SUBAGENT_CALL,
            {"target_agent_id": "worker-agent", "task": goal},
        )
        worker_output = await self._call_worker(message, goal)
        yield self._event(
            message,
            4,
            AgentEventType.MESSAGE_DELTA,
            {"delta": worker_output.get("output", {}).get("result", "")},
        )
        yield self._event(
            message,
            5,
            AgentEventType.COMPLETED,
            {"goal": goal, "worker": worker_output},
        )

    async def _call_worker(self, message: AgentMessage, task: str) -> dict[str, Any]:
        if not self.gateway_token:
            return {
                "mode": "local-fallback",
                "output": {"result": f"planned worker task: {task}"},
            }
        payload = {
            "session_id": message.session_id,
            "trace_id": message.trace_id,
            "payload": {"task": task},
            "caller_agent_id": self.manifest.agent_id,
            "parent_run_id": message.run_id,
            "metadata": {
                "a2a_depth": int(message.metadata.get("a2a_depth") or 0) + 1,
            },
            "run_id": str(uuid4()),
        }
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.gateway_url}/v1/agents/worker-agent/invoke",
                json=payload,
                headers={"Authorization": f"Bearer {self.gateway_token}"},
            )
            response.raise_for_status()
            return response.json()


def create_planner_manifest(endpoint: str | None = "http://localhost:8010") -> AgentManifest:
    return AgentManifest(
        agent_id="planner-agent",
        version="0.1.0",
        name="Planner Agent",
        description="Plans complex tasks and delegates concrete work through the Gateway.",
        runtime=AgentRuntimeKind.DEEP_AGENTS,
        endpoint=endpoint,
        capabilities=[Capability(name="plan_and_delegate", description="Plan a task and call worker-agent.")],
        input_schema={
            "type": "object",
            "properties": {"goal": {"type": "string"}},
            "required": ["goal"],
        },
        output_schema={
            "type": "object",
            "properties": {"plan": {"type": "array"}, "worker": {"type": "object"}},
            "required": ["plan", "worker"],
        },
        permissions=PermissionSet(scopes=["agent:invoke"], allowed_agents=["worker-agent"], allowed_tools=[]),
    )


def create_planner_agent(
    endpoint: str | None = "http://localhost:8010",
    gateway_url: str = "http://localhost:8000",
    gateway_token: str | None = None,
) -> PlannerAgent:
    return PlannerAgent(create_planner_manifest(endpoint), gateway_url=gateway_url, gateway_token=gateway_token)


app = create_agent_app(
    create_planner_agent(
        gateway_url=os.getenv("AGENT_GATEWAY_URL", "http://localhost:8000"),
        gateway_token=os.getenv("PLANNER_GATEWAY_TOKEN"),
    )
)
