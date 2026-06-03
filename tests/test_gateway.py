from __future__ import annotations

from collections.abc import AsyncIterator
import jwt
from fastapi.testclient import TestClient

from agent_gateway.app import create_gateway_app
from agent_gateway.client import AgentHttpClient
from agent_gateway.registry import AgentRegistry
from agent_gateway.state import InMemoryGatewayState
from agents_platform_sdk.contracts import (
    AgentEvent,
    AgentEventType,
    AgentManifest,
    AgentMessage,
    AgentResponse,
    AgentRuntimeKind,
    Capability,
    PermissionSet,
)
from examples.worker_agent.agent import create_worker_manifest
from examples.planner_agent.agent import create_planner_manifest


class FakeAgentClient(AgentHttpClient):
    def __init__(self) -> None:
        self.cancelled: list[str] = []

    async def invoke(self, manifest: AgentManifest, message: AgentMessage) -> AgentResponse:
        return AgentResponse(
            run_id=message.run_id,
            trace_id=message.trace_id,
            session_id=message.session_id,
            output={
                "agent_id": manifest.agent_id,
                "payload": message.payload,
                "user_id": message.user_id,
                "tenant_id": message.tenant_id,
            },
        )

    async def stream(self, manifest: AgentManifest, message: AgentMessage) -> AsyncIterator[AgentEvent]:
        yield AgentEvent(
            sequence=1,
            run_id=message.run_id,
            trace_id=message.trace_id,
            session_id=message.session_id,
            type=AgentEventType.STARTED,
            payload={"agent_id": manifest.agent_id},
        )
        yield AgentEvent(
            sequence=2,
            run_id=message.run_id,
            trace_id=message.trace_id,
            session_id=message.session_id,
            type=AgentEventType.COMPLETED,
            payload={"ok": True},
        )

    async def cancel(self, manifest: AgentManifest, run_id: str) -> None:
        self.cancelled.append(run_id)


def _token(scopes: list[str] | None = None) -> str:
    return jwt.encode(
        {"sub": "u1", "tenant_id": "tenant-a", "scopes": scopes or ["agent:invoke"]},
        "dev-secret",
        algorithm="HS256",
    )


def _client(fake: FakeAgentClient | None = None) -> tuple[TestClient, InMemoryGatewayState, FakeAgentClient]:
    fake = fake or FakeAgentClient()
    state = InMemoryGatewayState()
    registry = AgentRegistry(
        [
            create_worker_manifest("http://worker.test"),
            create_planner_manifest("http://planner.test"),
        ]
    )
    app = create_gateway_app(registry=registry, state=state, client=fake)
    return TestClient(app), state, fake


def test_gateway_invoke_routes_to_agent() -> None:
    client, state, _ = _client()

    response = client.post(
        "/v1/agents/worker-agent/invoke",
        headers={"Authorization": f"Bearer {_token()}"},
        json={"session_id": "s1", "trace_id": "t1", "payload": {"task": "demo"}},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["output"]["agent_id"] == "worker-agent"
    assert body["output"]["user_id"] == "u1"
    assert len(state.runs) == 1
    assert state.audit[-1].event == "invoke_completed"


def test_gateway_stream_forwards_sse_events() -> None:
    client, state, _ = _client()

    with client.stream(
        "POST",
        "/v1/agents/worker-agent/stream",
        headers={"Authorization": f"Bearer {_token()}"},
        json={"session_id": "s1", "trace_id": "t1", "payload": {"task": "demo"}},
    ) as response:
        text = response.read().decode()

    assert response.status_code == 200
    assert "event: started" in text
    assert "event: completed" in text
    assert next(iter(state.runs.values())).status == "completed"


def test_gateway_register_requires_scope() -> None:
    client, _, _ = _client()
    manifest = AgentManifest(
        agent_id="new-agent",
        version="0.1.0",
        name="New Agent",
        runtime=AgentRuntimeKind.CUSTOM,
        capabilities=[Capability(name="new")],
        permissions=PermissionSet(scopes=["agent:invoke"]),
    )

    denied = client.post(
        "/v1/agents/register",
        headers={"Authorization": f"Bearer {_token()}"},
        json=manifest.model_dump(mode="json"),
    )
    allowed = client.post(
        "/v1/agents/register",
        headers={"Authorization": f"Bearer {_token(['agent:invoke', 'gateway:register'])}"},
        json=manifest.model_dump(mode="json"),
    )

    assert denied.status_code == 403
    assert allowed.status_code == 200


def test_gateway_cancel_forwards_to_agent() -> None:
    client, _, fake = _client()
    run_id = "run-1"
    invoke = client.post(
        "/v1/agents/worker-agent/invoke",
        headers={"Authorization": f"Bearer {_token()}"},
        json={
            "session_id": "s1",
            "trace_id": "t1",
            "run_id": run_id,
            "payload": {"task": "demo"},
        },
    )
    assert invoke.status_code == 200

    response = client.post(
        f"/v1/runs/{run_id}/cancel",
        headers={"Authorization": f"Bearer {_token()}"},
    )

    assert response.status_code == 200
    assert fake.cancelled == [run_id]


def test_agent_to_agent_call_uses_registered_caller_permissions() -> None:
    client, _, _ = _client()

    allowed = client.post(
        "/v1/agents/worker-agent/invoke",
        headers={"Authorization": f"Bearer {_token()}"},
        json={
            "session_id": "s1",
            "trace_id": "t1",
            "caller_agent_id": "planner-agent",
            "parent_run_id": "planner-run",
            "metadata": {"a2a_depth": 1},
            "payload": {"task": "demo"},
        },
    )
    denied = client.post(
        "/v1/agents/planner-agent/invoke",
        headers={"Authorization": f"Bearer {_token()}"},
        json={
            "session_id": "s1",
            "trace_id": "t1",
            "caller_agent_id": "worker-agent",
            "parent_run_id": "worker-run",
            "metadata": {"a2a_depth": 1},
            "payload": {"goal": "demo"},
        },
    )

    assert allowed.status_code == 200
    assert denied.status_code == 403


def test_agent_to_agent_depth_limit() -> None:
    client, _, _ = _client()

    response = client.post(
        "/v1/agents/worker-agent/invoke",
        headers={"Authorization": f"Bearer {_token()}"},
        json={
            "session_id": "s1",
            "trace_id": "t1",
            "caller_agent_id": "planner-agent",
            "metadata": {"a2a_depth": 99},
            "payload": {"task": "demo"},
        },
    )

    assert response.status_code == 403
