from __future__ import annotations

from agents_platform_sdk.contracts import AgentManifest


class AgentRegistry:
    def __init__(self, manifests: list[AgentManifest] | None = None) -> None:
        self._agents: dict[str, AgentManifest] = {}
        for manifest in manifests or []:
            self.register(manifest)

    def register(self, manifest: AgentManifest) -> None:
        self._agents[manifest.agent_id] = manifest

    def get(self, agent_id: str) -> AgentManifest | None:
        return self._agents.get(agent_id)

    def list(self) -> list[AgentManifest]:
        return sorted(self._agents.values(), key=lambda item: item.agent_id)
