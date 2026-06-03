from __future__ import annotations

import httpx
import pytest

from agents_platform_sdk.contracts import AgentMessage
from examples.planner_agent.agent import create_planner_agent
from examples.worker_agent.agent import create_worker_agent


@pytest.mark.asyncio
async def test_worker_agent_invoke() -> None:
    agent = create_worker_agent(endpoint=None)
    response = await agent.invoke(
        AgentMessage(
            session_id="s1",
            trace_id="t1",
            user_id="u1",
            tenant_id="tenant",
            payload={"task": "demo"},
        )
    )

    assert response.output["result"] == "worker completed: demo"


@pytest.mark.asyncio
async def test_planner_agent_local_fallback_without_gateway_token() -> None:
    agent = create_planner_agent(endpoint=None, gateway_token=None)
    response = await agent.invoke(
        AgentMessage(
            session_id="s1",
            trace_id="t1",
            user_id="u1",
            tenant_id="tenant",
            payload={"goal": "demo"},
        )
    )

    assert response.output["plan"] == ["delegate to worker-agent: demo"]
    assert response.output["worker"]["mode"] == "local-fallback"


@pytest.mark.asyncio
async def test_planner_agent_calls_worker_through_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"output": {"result": "worker completed: demo"}}

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, url: str, json: dict, headers: dict) -> FakeResponse:
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    agent = create_planner_agent(
        endpoint=None,
        gateway_url="http://gateway.test",
        gateway_token="token-1",
    )

    response = await agent.invoke(
        AgentMessage(
            session_id="s1",
            trace_id="t1",
            user_id="u1",
            tenant_id="tenant",
            run_id="planner-run",
            payload={"goal": "demo"},
        )
    )

    assert captured["url"] == "http://gateway.test/v1/agents/worker-agent/invoke"
    assert captured["json"]["caller_agent_id"] == "planner-agent"
    assert captured["json"]["parent_run_id"] == "planner-run"
    assert captured["json"]["metadata"]["a2a_depth"] == 1
    assert captured["headers"]["Authorization"] == "Bearer token-1"
    assert response.output["worker"]["output"]["result"] == "worker completed: demo"
