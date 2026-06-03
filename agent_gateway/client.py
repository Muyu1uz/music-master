from __future__ import annotations

from typing import AsyncIterator

import httpx

from agents_platform_sdk.contracts import AgentEvent, AgentManifest, AgentMessage, AgentResponse


class AgentHttpClient:
    def __init__(self, timeout: float = 60) -> None:
        self.timeout = timeout

    async def invoke(self, manifest: AgentManifest, message: AgentMessage) -> AgentResponse:
        if not manifest.endpoint:
            raise ValueError(f"agent {manifest.agent_id} has no endpoint")
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{str(manifest.endpoint).rstrip('/')}/invoke",
                json=message.model_dump(mode="json"),
            )
            response.raise_for_status()
        return AgentResponse.model_validate(response.json())

    async def stream(self, manifest: AgentManifest, message: AgentMessage) -> AsyncIterator[AgentEvent]:
        if not manifest.endpoint:
            raise ValueError(f"agent {manifest.agent_id} has no endpoint")
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                f"{str(manifest.endpoint).rstrip('/')}/stream",
                json=message.model_dump(mode="json"),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    yield AgentEvent.model_validate_json(line[6:])

    async def cancel(self, manifest: AgentManifest, run_id: str) -> None:
        if not manifest.endpoint:
            raise ValueError(f"agent {manifest.agent_id} has no endpoint")
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{str(manifest.endpoint).rstrip('/')}/runs/{run_id}/cancel")
            response.raise_for_status()
