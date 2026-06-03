from __future__ import annotations

from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from agent_gateway.auth import JwtAuthenticator, Principal, assert_scopes
from agent_gateway.client import AgentHttpClient
from agent_gateway.config import GatewaySettings, load_registry_file
from agent_gateway.registry import AgentRegistry
from agent_gateway.state import AuditRecord, InMemoryGatewayState, PostgresRedisGatewayState, RunRecord
from agents_platform_sdk.contracts import (
    AgentError,
    AgentEvent,
    AgentEventType,
    AgentManifest,
    AgentMessage,
    AgentResponse,
)


def create_gateway_app(
    settings: GatewaySettings | None = None,
    registry: AgentRegistry | None = None,
    state: InMemoryGatewayState | None = None,
    client: AgentHttpClient | None = None,
) -> FastAPI:
    settings = settings or GatewaySettings()
    registry = registry or AgentRegistry(load_registry_file(settings.registry_file))
    state = state or _create_state(settings)
    client = client or AgentHttpClient()
    auth = JwtAuthenticator(settings.jwt_secret)

    app = FastAPI(title="Agent Gateway")
    app.state.registry = registry
    app.state.gateway_state = state

    async def principal_dep(request: Request) -> Principal:
        return await auth.require_principal(request.headers.get("authorization", ""))

    @app.get("/v1/health")
    async def health() -> dict:
        return {"status": "ok", "agents": len(registry.list())}

    @app.get("/v1/agents")
    async def list_agents(_: Principal = Depends(principal_dep)) -> dict:
        return {"agents": [agent.model_dump(mode="json") for agent in registry.list()]}

    @app.get("/v1/agents/{agent_id}")
    async def get_agent(agent_id: str, _: Principal = Depends(principal_dep)) -> dict:
        manifest = _get_manifest(registry, agent_id)
        return manifest.model_dump(mode="json")

    @app.post("/v1/agents/register")
    async def register_agent(manifest: AgentManifest, principal: Principal = Depends(principal_dep)) -> dict:
        assert_scopes(principal, ["gateway:register"])
        registry.register(manifest)
        state.add_audit(
            AuditRecord(
                event="agent_registered",
                agent_id=manifest.agent_id,
                user_id=principal.user_id,
                tenant_id=principal.tenant_id,
            )
        )
        return {"registered": True, "agent_id": manifest.agent_id}

    @app.post("/v1/agents/{agent_id}/invoke")
    async def invoke_agent(
        agent_id: str,
        body: dict,
        principal: Principal = Depends(principal_dep),
    ) -> dict:
        manifest = _get_manifest(registry, agent_id)
        _authorize_agent_call(registry, manifest, principal, body, settings.a2a_max_depth)
        message = _build_message(body, principal)
        _record_run(state, manifest, message, body)
        try:
            response = await client.invoke(manifest, message)
        except Exception as exc:
            error = AgentError(code="upstream_error", message=str(exc), upstream_agent_id=agent_id)
            state.update_run_status(message.run_id, "failed")
            return AgentResponse(
                run_id=message.run_id,
                trace_id=message.trace_id,
                session_id=message.session_id,
                error=error,
            ).model_dump(mode="json")
        state.update_run_status(message.run_id, "completed" if response.error is None else "failed")
        _audit_call(state, "invoke_completed", manifest, message, principal)
        return response.model_dump(mode="json")

    @app.post("/v1/agents/{agent_id}/stream")
    async def stream_agent(
        agent_id: str,
        body: dict,
        principal: Principal = Depends(principal_dep),
    ) -> StreamingResponse:
        manifest = _get_manifest(registry, agent_id)
        _authorize_agent_call(registry, manifest, principal, body, settings.a2a_max_depth)
        message = _build_message(body, principal)
        _record_run(state, manifest, message, body)

        async def event_source():
            terminal_seen = False
            try:
                async for event in client.stream(manifest, message):
                    if event.is_terminal:
                        terminal_seen = True
                        state.update_run_status(message.run_id, event.type)
                    yield _sse(event)
                if not terminal_seen:
                    failed = _event(message, 999999, AgentEventType.FAILED, {"code": "missing_terminal_event"})
                    state.update_run_status(message.run_id, "failed")
                    yield _sse(failed)
            except Exception as exc:
                failed = _event(
                    message,
                    999999,
                    AgentEventType.FAILED,
                    {"code": "upstream_error", "message": str(exc)},
                )
                state.update_run_status(message.run_id, "failed")
                yield _sse(failed)
            finally:
                _audit_call(state, "stream_completed", manifest, message, principal)

        return StreamingResponse(event_source(), media_type="text/event-stream")

    @app.post("/v1/runs/{run_id}/cancel")
    async def cancel_run(run_id: str, principal: Principal = Depends(principal_dep)) -> dict:
        record = state.runs.get(run_id)
        if not record:
            raise HTTPException(status_code=404, detail="run not found")
        if record.user_id != principal.user_id and "gateway:admin" not in principal.scopes:
            raise HTTPException(status_code=403, detail="cannot cancel this run")
        manifest = _get_manifest(registry, record.agent_id)
        state.cancel(run_id)
        await client.cancel(manifest, run_id)
        state.add_audit(
            AuditRecord(
                event="run_cancelled",
                run_id=run_id,
                agent_id=record.agent_id,
                user_id=principal.user_id,
                tenant_id=principal.tenant_id,
                trace_id=record.trace_id,
            )
        )
        return {"run_id": run_id, "cancelled": True}

    return app


def _create_state(settings: GatewaySettings) -> InMemoryGatewayState:
    if settings.postgres_dsn and settings.redis_url:
        return PostgresRedisGatewayState(settings.postgres_dsn, settings.redis_url)
    return InMemoryGatewayState()


def _get_manifest(registry: AgentRegistry, agent_id: str) -> AgentManifest:
    manifest = registry.get(agent_id)
    if not manifest:
        raise HTTPException(status_code=404, detail="agent not found")
    return manifest


def _authorize_agent_call(
    registry: AgentRegistry,
    manifest: AgentManifest,
    principal: Principal,
    body: dict,
    max_depth: int,
) -> None:
    assert_scopes(principal, manifest.permissions.scopes)
    caller_agent_id = body.get("caller_agent_id") or body.get("metadata", {}).get("caller_agent_id")
    depth = int(body.get("a2a_depth") or body.get("metadata", {}).get("a2a_depth") or 0)
    if depth > max_depth:
        raise HTTPException(status_code=403, detail="agent-to-agent max depth exceeded")
    if caller_agent_id:
        caller_manifest = registry.get(caller_agent_id)
        if not caller_manifest:
            raise HTTPException(status_code=403, detail="caller agent is not registered")
        if manifest.agent_id == caller_agent_id:
            raise HTTPException(status_code=403, detail="agent-to-agent self-call is not allowed")
        if manifest.agent_id not in caller_manifest.permissions.allowed_agents:
            raise HTTPException(status_code=403, detail="agent-to-agent target not allowed")


def _build_message(body: dict, principal: Principal) -> AgentMessage:
    metadata = dict(body.get("metadata") or {})
    if body.get("caller_agent_id"):
        metadata["caller_agent_id"] = body["caller_agent_id"]
    if body.get("parent_run_id"):
        metadata["parent_run_id"] = body["parent_run_id"]
    depth = int(metadata.get("a2a_depth") or body.get("a2a_depth") or 0)
    metadata["a2a_depth"] = depth
    return AgentMessage(
        session_id=str(body.get("session_id") or uuid4()),
        trace_id=str(body.get("trace_id") or uuid4()),
        user_id=principal.user_id,
        tenant_id=principal.tenant_id,
        run_id=str(body.get("run_id") or uuid4()),
        payload=body.get("payload") or {},
        attachments=body.get("attachments") or [],
        metadata=metadata,
    )


def _record_run(
    state: InMemoryGatewayState,
    manifest: AgentManifest,
    message: AgentMessage,
    body: dict,
) -> None:
    state.put_run(
        RunRecord(
            run_id=message.run_id,
            agent_id=manifest.agent_id,
            session_id=message.session_id,
            trace_id=message.trace_id,
            user_id=message.user_id,
            tenant_id=message.tenant_id,
            parent_run_id=message.metadata.get("parent_run_id"),
            caller_agent_id=message.metadata.get("caller_agent_id"),
        )
    )
    state.add_audit(
        AuditRecord(
            event="invoke_started",
            run_id=message.run_id,
            agent_id=manifest.agent_id,
            user_id=message.user_id,
            tenant_id=message.tenant_id,
            trace_id=message.trace_id,
            details={"stream": bool(body.get("stream"))},
        )
    )


def _audit_call(
    state: InMemoryGatewayState,
    event: str,
    manifest: AgentManifest,
    message: AgentMessage,
    principal: Principal,
) -> None:
    state.add_audit(
        AuditRecord(
            event=event,
            run_id=message.run_id,
            agent_id=manifest.agent_id,
            user_id=principal.user_id,
            tenant_id=principal.tenant_id,
            trace_id=message.trace_id,
        )
    )


def _event(
    message: AgentMessage,
    sequence: int,
    event_type: AgentEventType,
    payload: dict,
) -> AgentEvent:
    return AgentEvent(
        sequence=sequence,
        run_id=message.run_id,
        trace_id=message.trace_id,
        session_id=message.session_id,
        type=event_type,
        payload=payload,
    )


def _sse(event: AgentEvent) -> str:
    return f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"
