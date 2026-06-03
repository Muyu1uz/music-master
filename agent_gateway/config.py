from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from agents_platform_sdk.contracts import AgentManifest


class GatewaySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT_GATEWAY_")

    jwt_secret: str = "dev-secret"
    registry_file: str | None = "config/agents.json"
    a2a_max_depth: int = 4
    postgres_dsn: str | None = None
    redis_url: str | None = None


class RegistryConfig(BaseModel):
    agents: list[AgentManifest] = Field(default_factory=list)


def load_registry_file(path: str | None) -> list[AgentManifest]:
    if not path:
        return []
    file_path = Path(path)
    if not file_path.exists():
        return []
    data = json.loads(file_path.read_text(encoding="utf-8"))
    config = RegistryConfig.model_validate(data)
    return config.agents
