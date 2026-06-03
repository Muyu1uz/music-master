from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from agents_platform_sdk.contracts import AgentMessage
from agents_platform_sdk.runtime import BaseAgent


def create_agent_app(agent: BaseAgent) -> FastAPI:
    app = FastAPI(title=f"{agent.manifest.name} Agent")

    @app.get("/manifest")
    async def manifest() -> dict:
        return agent.manifest.model_dump(mode="json")

    @app.post("/invoke")
    async def invoke(message: AgentMessage) -> dict:
        response = await agent.invoke(message)
        return response.model_dump(mode="json")

    @app.post("/stream")
    async def stream(message: AgentMessage) -> StreamingResponse:
        async def event_source():
            async for event in agent.stream(message):
                payload = event.model_dump_json()
                yield f"event: {event.type}\ndata: {payload}\n\n"

        return StreamingResponse(event_source(), media_type="text/event-stream")

    @app.post("/runs/{run_id}/cancel")
    async def cancel(run_id: str) -> dict:
        await agent.cancel(run_id)
        return {"run_id": run_id, "cancelled": True}

    @app.get("/health")
    async def health() -> dict:
        response = await agent.health()
        return response.model_dump(mode="json")

    return app


def encode_sse(event_name: str, payload: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"
