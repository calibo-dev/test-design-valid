"""Completed agent turns stored in the parent graph's thread-scoped state."""
from __future__ import annotations

from typing import Any


def merge_agent_memory(
    current: dict[str, dict[str, Any]], updates: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Replace one node's snapshot without dropping parallel nodes' snapshots."""
    return {**current, **updates}
