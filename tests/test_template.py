import asyncio
from types import SimpleNamespace

import pytest

from latest_ai_development.config import validators


def test_template_configuration_is_valid() -> None:
    validators._validate_tools_config()
    validators._validate_mcp_config()
    validators._validate_agents_config()
    validators._validate_graph_config()


@pytest.fixture
def connection_tools(monkeypatch):
    from latest_ai_development.tools import connection, tool_registry

    connections = {"primary": {
        "connector": {"category": "RDBMS", "type": "SNOWFLAKE"},
        "configuration": {"account": "account-one"},
    }, "secondary": {
        "connector": {"category": "RDBMS", "type": "SNOWFLAKE"},
        "configuration": {"account": "account-two"},
    }}
    tools = {name: {"factory": "example:create_tool", "connection_name": ref}
             for name, ref in (("One", "primary"), ("Two", "primary"), ("Three", "secondary"))}
    monkeypatch.setattr(connection, "get_connections_config", lambda: {"connections": connections})
    monkeypatch.setattr(validators, "get_connections_config", lambda: {"connections": connections})
    monkeypatch.setattr(validators, "get_tools_config", lambda: {"tools": tools})
    monkeypatch.setattr(tool_registry, "get_tools_config", lambda: {"tools": tools})
    created = []

    def factory(*, tool_name, tool_config):
        tool = SimpleNamespace(name=tool_name, config=tool_config, close=lambda: None)
        created.append(tool)
        return tool

    monkeypatch.setattr(validators, "_resolve_reference", lambda ref: factory)
    monkeypatch.setattr(
        tool_registry, "import_module", lambda module: SimpleNamespace(create_tool=factory)
    )
    monkeypatch.setattr(tool_registry, "REGISTERED_TOOLS", {})
    return tools, connections, created, tool_registry


def test_named_connections_resolve_validate_and_preserve_tool_cache(connection_tools):
    tools, _, created, registry = connection_tools
    assert validators._validate_tools_config() == set(tools)
    loaded = registry.get_tools_by_names(["One", "Two", "Three", "One"])
    assert len(loaded) == 3
    assert loaded[0].config["configuration"] == loaded[1].config["configuration"]
    assert loaded[2].config["configuration"]["account"] == "account-two"
    assert "configuration" not in tools["One"]
    assert registry.get_tools_by_names(["One"])[0] is loaded[0]
    assert len(created) == 3
    asyncio.run(registry.close_registered_tools())
    assert registry.REGISTERED_TOOLS == {}


@pytest.mark.parametrize("change, message", [
    ({"connection_name": "missing"}, "undefined connection 'missing'"),
    ({"connection_name": ""}, "non-empty string"),
    ({"configuration": {}}, "move connector/configuration"),
    ({"factory_kwargs": {"tool_config": {}}}, "must not override"),
])
def test_named_connection_errors_match_startup_and_runtime(connection_tools, change, message):
    tools, _, _, registry = connection_tools
    tools["One"].update(change)
    with pytest.raises(ValueError, match=message):
        validators._validate_tools_config()
    with pytest.raises(ValueError, match=message):
        registry.get_tools_by_names(["One"])


def test_invalid_connection_definition_rejected(connection_tools):
    _, connections, _, _ = connection_tools
    connections["primary"]["connector"] = {}
    with pytest.raises(ValueError, match="requires connector.category"):
        validators._validate_tools_config()


def test_tools_without_connection_reference_keep_existing_factory_contract(connection_tools):
    tools, _, _, registry = connection_tools
    tools["One"].pop("connection_name")
    tools["One"]["configuration"] = {"account": "legacy"}
    validators._validate_tools_config()
    assert registry.get_tools_by_names(["One"])[0].config == tools["One"]
