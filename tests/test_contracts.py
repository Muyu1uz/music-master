from agents_platform_sdk.contracts import (
    AgentEvent,
    AgentEventType,
    AgentManifest,
    AgentMessage,
    AgentRuntimeKind,
    Capability,
    PermissionSet,
    ToolContract,
)


def test_manifest_exports_json_schema() -> None:
    manifest = AgentManifest(
        agent_id="test-agent",
        version="0.1.0",
        name="Test Agent",
        runtime=AgentRuntimeKind.CUSTOM,
        capabilities=[Capability(name="test")],
        permissions=PermissionSet(scopes=["agent:invoke"]),
        tools=[ToolContract(name="lookup", parameters_schema={"type": "object"})],
    )

    assert manifest.model_dump(mode="json")["runtime"] == "custom"
    schema = AgentManifest.model_json_schema()
    assert "agent_id" in schema["properties"]


def test_agent_message_defaults_run_id() -> None:
    message = AgentMessage(
        session_id="s1",
        trace_id="t1",
        user_id="u1",
        tenant_id="tenant",
        payload={"goal": "demo"},
    )

    assert message.run_id
    assert message.metadata == {}


def test_terminal_event_detection() -> None:
    event = AgentEvent(
        sequence=1,
        run_id="r1",
        trace_id="t1",
        session_id="s1",
        type=AgentEventType.COMPLETED,
    )

    assert event.is_terminal is True
