from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class RunRecord(BaseModel):
    run_id: str
    agent_id: str
    session_id: str
    trace_id: str
    user_id: str
    tenant_id: str
    parent_run_id: str | None = None
    caller_agent_id: str | None = None
    status: str = "running"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AuditRecord(BaseModel):
    event: str
    run_id: str | None = None
    agent_id: str | None = None
    user_id: str | None = None
    tenant_id: str | None = None
    trace_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class InMemoryGatewayState:
    def __init__(self) -> None:
        self.runs: dict[str, RunRecord] = {}
        self.cancelled: set[str] = set()
        self.audit: list[AuditRecord] = []

    def put_run(self, record: RunRecord) -> None:
        self.runs[record.run_id] = record

    def update_run_status(self, run_id: str, status: str) -> None:
        if run_id in self.runs:
            record = self.runs[run_id]
            record.status = status
            record.updated_at = datetime.now(timezone.utc)

    def cancel(self, run_id: str) -> None:
        self.cancelled.add(run_id)
        self.update_run_status(run_id, "cancelled")

    def add_audit(self, record: AuditRecord) -> None:
        self.audit.append(record)


class PostgresRedisGatewayState(InMemoryGatewayState):
    """Postgres primary state with Redis short-lived cancellation markers.

    The class keeps the in-memory dictionaries updated as a local read-through
    cache for tests and simple app introspection.
    """

    def __init__(self, postgres_dsn: str, redis_url: str) -> None:
        super().__init__()
        try:
            import psycopg
            import redis
        except ImportError as exc:
            raise RuntimeError("Install psycopg and redis to use PostgresRedisGatewayState.") from exc
        self._psycopg = psycopg
        self._pool_dsn = postgres_dsn
        self._redis = redis.Redis.from_url(redis_url, decode_responses=True)
        self._ensure_schema()

    def put_run(self, record: RunRecord) -> None:
        super().put_run(record)
        with self._psycopg.connect(self._pool_dsn) as conn:
            conn.execute(
                """
                insert into agent_runs
                  (run_id, agent_id, session_id, trace_id, user_id, tenant_id,
                   parent_run_id, caller_agent_id, status, created_at, updated_at)
                values
                  (%(run_id)s, %(agent_id)s, %(session_id)s, %(trace_id)s, %(user_id)s,
                   %(tenant_id)s, %(parent_run_id)s, %(caller_agent_id)s, %(status)s,
                   %(created_at)s, %(updated_at)s)
                on conflict (run_id) do update set
                  status = excluded.status,
                  updated_at = excluded.updated_at
                """,
                record.model_dump(mode="python"),
            )

    def update_run_status(self, run_id: str, status: str) -> None:
        super().update_run_status(run_id, status)
        with self._psycopg.connect(self._pool_dsn) as conn:
            conn.execute(
                "update agent_runs set status = %s, updated_at = %s where run_id = %s",
                (status, datetime.now(timezone.utc), run_id),
            )

    def cancel(self, run_id: str) -> None:
        super().cancel(run_id)
        self._redis.setex(f"cancel:{run_id}", 3600, "1")

    def add_audit(self, record: AuditRecord) -> None:
        super().add_audit(record)
        with self._psycopg.connect(self._pool_dsn) as conn:
            conn.execute(
                """
                insert into agent_audit
                  (event, run_id, agent_id, user_id, tenant_id, trace_id, details, created_at)
                values
                  (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    record.event,
                    record.run_id,
                    record.agent_id,
                    record.user_id,
                    record.tenant_id,
                    record.trace_id,
                    json.dumps(record.details),
                    record.created_at,
                ),
            )

    def _ensure_schema(self) -> None:
        with self._psycopg.connect(self._pool_dsn) as conn:
            conn.execute(
                """
                create table if not exists agent_runs (
                    run_id text primary key,
                    agent_id text not null,
                    session_id text not null,
                    trace_id text not null,
                    user_id text not null,
                    tenant_id text not null,
                    parent_run_id text,
                    caller_agent_id text,
                    status text not null,
                    created_at timestamptz not null,
                    updated_at timestamptz not null
                )
                """
            )
            conn.execute(
                """
                create table if not exists agent_audit (
                    id bigserial primary key,
                    event text not null,
                    run_id text,
                    agent_id text,
                    user_id text,
                    tenant_id text,
                    trace_id text,
                    details jsonb not null default '{}'::jsonb,
                    created_at timestamptz not null
                )
                """
            )
