from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from latest_ai_development.config.settings import get_connections_config


def resolve_tool_config(tool_name: str, tool_config: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve a named connection without changing the tool factory interface.

    Generated connector connection/secret/lifecycle functions also belong in this
    module. Tool schemas, metadata retrieval and query execution stay in the tool
    module. Resolution does not open a connection or fetch credentials.
    """
    resolved = dict(tool_config)
    if "connection_name" not in resolved:
        return resolved
    name = resolved["connection_name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Tool '{tool_name}' connection_name must be a non-empty string")
    if "connector" in resolved or "configuration" in resolved:
        raise ValueError(
            f"Tool '{tool_name}' must move connector/configuration to connection.yml "
            "when using connection_name"
        )
    connections = get_connections_config().get("connections")
    connection = connections.get(name) if isinstance(connections, Mapping) else None
    if not isinstance(connection, Mapping):
        raise ValueError(f"Tool '{tool_name}' references undefined connection '{name}'")
    if not isinstance(connection.get("connector"), Mapping) or not isinstance(
        connection.get("configuration"), Mapping
    ):
        raise ValueError(f"Connection '{name}' requires connector and configuration mappings")
    resolved["connector"] = dict(connection["connector"])
    resolved["configuration"] = dict(connection["configuration"])
    return resolved
