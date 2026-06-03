from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


JsonSchema = dict[str, Any]


class AgentRuntimeKind(StrEnum):
    DEEP_AGENTS = "deepagents"
    LANGGRAPH = "langgraph"
    CUSTOM = "custom"


class AgentEventType(StrEnum):
    STARTED = "started"
    THINKING = "thinking"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    SUBAGENT_CALL = "subagent_call"
    MESSAGE_DELTA = "message_delta"
    INTERRUPTED = "interrupted"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_EVENT_TYPES = {
    AgentEventType.COMPLETED,
    AgentEventType.FAILED,
    AgentEventType.CANCELLED,
}


class Capability(BaseModel):
    name: str
    description: str | None = None


class PermissionSet(BaseModel):
    scopes: list[str] = Field(default_factory=list)
    allowed_agents: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)


class ModelPreference(BaseModel):
    provider: str | None = None
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, gt=0)


class ToolContract(BaseModel):
    name: str
    description: str | None = None
    parameters_schema: JsonSchema = Field(default_factory=dict)
    required_scopes: list[str] = Field(default_factory=list)
    timeout_seconds: float = Field(default=30, gt=0)
    max_retries: int = Field(default=0, ge=0)
    retryable_error_codes: list[str] = Field(default_factory=list)
    side_effects: bool = False


class AgentManifest(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    agent_id: str
    version: str
    name: str
    description: str | None = None
    runtime: AgentRuntimeKind = AgentRuntimeKind.CUSTOM
    endpoint: HttpUrl | None = None
    capabilities: list[Capability] = Field(default_factory=list)
    input_schema: JsonSchema = Field(default_factory=dict)
    output_schema: JsonSchema = Field(default_factory=dict)
    tools: list[ToolContract] = Field(default_factory=list)
    permissions: PermissionSet = Field(default_factory=PermissionSet)
    model_preferences: list[ModelPreference] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Attachment(BaseModel):
    name: str
    content_type: str
    url: str | None = None
    data: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentMessage(BaseModel):
    session_id: str
    trace_id: str
    user_id: str
    tenant_id: str
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    payload: dict[str, Any]
    attachments: list[Attachment] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentError(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    retryable: bool = False
    upstream_agent_id: str | None = None
    upstream_trace_id: str | None = None


class AgentResponse(BaseModel):
    run_id: str
    trace_id: str
    session_id: str
    output: dict[str, Any] = Field(default_factory=dict)
    error: AgentError | None = None


class AgentEvent(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    event_id: str = Field(default_factory=lambda: str(uuid4()))
    sequence: int
    run_id: str
    trace_id: str
    session_id: str
    type: AgentEventType
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def is_terminal(self) -> bool:
        return self.type in TERMINAL_EVENT_TYPES


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "down"]
    agent_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
