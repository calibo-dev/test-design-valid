from __future__ import annotations

import asyncio
import logging
from inspect import isawaitable
from typing import Any
from uuid import uuid4

from jsonschema import Draft202012Validator
from langgraph.types import Command, StateSnapshot
from referencing import Registry

from latest_ai_development.config.settings import get_graph_config, get_settings
from latest_ai_development.graph.context import RuntimeContext
from latest_ai_development.graph.graph_builder import GraphBuilder
from latest_ai_development.graph.state import (
    INPUT_FIELDS,
    OUTPUT_FIELDS,
    REQUIRED_INPUT_FIELDS,
    State,
    state_defaults,
)
from latest_ai_development.logging_utils import configure_logging, summarize_state_keys
from latest_ai_development.tools.tool_registry import close_registered_tools
from latest_ai_development.tracking import atrace_workflow_execution

logger = logging.getLogger(__name__)


class InvalidResumeValue(ValueError):
    """The submitted answer does not satisfy the pending interrupt contract."""


def _pending_interrupts(snapshot: StateSnapshot) -> dict[str, str]:
    return {
        item.id: task.name
        for task in snapshot.tasks
        for item in task.interrupts
    }


class LatestAiDevelopmentWorkflow:
    """Workflow controller for the LangGraph template."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.graph_config = get_graph_config()
        self.final_output_field = str(
            self.graph_config.get("final_output_field", "final_response") or "final_response"
        )
        self.save_output = bool(self.graph_config.get("execution", {}).get("save_output", False))
        configure_logging(getattr(self.settings, "log_level", "INFO"))
        self._graph = None
        self._active_threads: set[str] = set()
        logger.info(
            "Workflow initialized | entry_point=%s | final_output_field=%s | save_output=%s",
            self.graph_config.get("entry_point"),
            self.final_output_field,
            self.save_output,
        )

    def get_graph(self):
        if self._graph is None:
            logger.info("Building LangGraph workflow")
            self._graph = GraphBuilder.build()
        else:
            logger.debug("Using cached LangGraph workflow")
        return self._graph

    @staticmethod
    def required_inputs() -> tuple[str, ...]:
        """Return required public inputs declared by InputState."""
        return REQUIRED_INPUT_FIELDS

    @staticmethod
    def input_fields() -> tuple[str, ...]:
        """Return every accepted public input declared by InputState."""
        return INPUT_FIELDS

    @staticmethod
    def output_fields() -> tuple[str, ...]:
        """Return public outputs declared by OutputState."""
        return OUTPUT_FIELDS

    async def astart(self) -> None:
        """Compile all configured nodes and agents during application startup."""
        self.get_graph()

    async def aclose(self) -> None:
        """Release graph and tool resources owned by this workflow process."""
        graph = self._graph
        self._graph = None
        close = getattr(graph, "aclose", None) or getattr(graph, "close", None)
        try:
            if callable(close):
                result = close()
                if isawaitable(result):
                    await result
        finally:
            await close_registered_tools()

    def build_initial_state(
        self,
        inputs: dict[str, Any] | None = None,
        *,
        user_input: str | None = None,
    ) -> State:
        """Build state from the generated public input contract.

        ``user_input`` remains as a compatibility shim for the starter example;
        generated workflows pass their complete input mapping.
        """
        values = dict(inputs or {})
        if user_input is not None and "user_input" not in values:
            values["user_input"] = user_input
        missing = [field for field in self.required_inputs() if field not in values]
        if missing:
            raise ValueError(f"Missing required workflow inputs: {missing}")
        initial_state = state_defaults()
        initial_state.update(
            {
                field: values[field]
                for field in self.input_fields()
                if field in values
            }
        )
        logger.debug(
            "Initial state prepared | state_keys=%s",
            summarize_state_keys(initial_state),
        )
        return initial_state

    def build_runtime_context(
        self,
        overrides: dict[str, Any] | None = None,
    ) -> RuntimeContext:
        configured_defaults = self.graph_config.get("runtime_context", {}).get("defaults", {})
        values = dict(configured_defaults)
        values.update(overrides or {})
        return {"values": values}

    async def akickoff(
        self,
        inputs: dict[str, Any],
        flow_run_id: str | None = None,
        *,
        thread_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> State:
        flow_run_id = str(flow_run_id or inputs.get("flow_run_id") or uuid4().hex[:12]).strip()
        if not flow_run_id:
            flow_run_id = uuid4().hex[:12]
        thread_id = str(thread_id or inputs.get("thread_id") or flow_run_id).strip()

        logger.info(
            "Workflow started | flow_run_id=%s | thread_id=%s",
            flow_run_id,
            thread_id,
        )

        initial_state = self.build_initial_state(inputs)
        result = await self._ainvoke(
            initial_state,
            flow_run_id=flow_run_id,
            inputs=inputs,
            thread_id=thread_id,
            context=self.build_runtime_context(context or inputs.get("context")),
        )
        self._save_result(result, flow_run_id=flow_run_id)
        logger.info("Workflow completed | flow_run_id=%s", flow_run_id)
        return result

    def _resume_contract(self, node_id: str) -> tuple[str, dict[str, Any]] | None:
        node = self.graph_config["nodes"].get(node_id, {})
        interaction = (node.get("metadata") or {}).get("user_interaction")
        if not interaction:
            return None
        field = interaction["response_field"]
        spec = self.graph_config["state_contract"]["fields"][field]
        schema = {"type": spec.get("field_type") or spec["type"], **(spec.get("json_schema") or {})}
        if spec.get("enum") is not None:
            schema["enum"] = spec["enum"]
        return field, schema

    async def describe_interrupts(self, interrupts: list[Any], thread_id: str) -> list[Any]:
        graph = self.get_graph()
        snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        pending = _pending_interrupts(snapshot)
        descriptions = []
        for item in interrupts:
            value = getattr(item, "value", item)
            interrupt_id = getattr(item, "id", "")
            node_id = pending.get(interrupt_id)
            contract = self._resume_contract(node_id) if node_id is not None else None
            if contract is not None:
                field, schema = contract
                value = {
                    **(value if isinstance(value, dict) else {"value": value}),
                    "id": interrupt_id,
                    "response_field": field,
                    "response_schema": schema,
                }
            descriptions.append(value)
        return descriptions

    def _validate_resume(self, value: Any, pending: dict[str, str]) -> Command:
        contracts = {
            interrupt_id: self._resume_contract(node_id)
            for interrupt_id, node_id in pending.items()
        }
        if not any(contracts.values()):
            return Command(resume=value)

        if isinstance(value, dict) and pending.keys() & value.keys():
            if value.keys() - pending.keys():
                raise InvalidResumeValue("Resume values must reference pending interrupt IDs")
            answers = value
        elif len(pending) == 1:
            answers = {next(iter(pending)): value}
        else:
            raise InvalidResumeValue("Provide a resume value keyed by interrupt ID")

        for interrupt_id, answer in answers.items():
            contract = contracts[interrupt_id]
            if contract is not None:
                field, schema = contract
                error = next(
                    Draft202012Validator(schema, registry=Registry()).iter_errors(answer), None
                )
                if error is not None:
                    raise InvalidResumeValue(f"Invalid resume value for '{field}': {error.message}")
        return Command(resume=answers)

    async def _ainvoke(
        self,
        graph_input: State | Command,
        *,
        flow_run_id: str,
        inputs: dict[str, Any],
        thread_id: str,
        context: RuntimeContext,
    ) -> State:
        if not thread_id.strip():
            raise ValueError("thread_id must not be empty")
        if thread_id in self._active_threads:
            raise ValueError("A request for this thread is already running")
        self._active_threads.add(thread_id)
        try:
            graph = self.get_graph()
            config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
            recursion_limit = self.graph_config.get("execution", {}).get("recursion_limit")
            if recursion_limit is not None:
                config["recursion_limit"] = recursion_limit
            if graph.checkpointer is not None:
                snapshot = await graph.aget_state(config)
                pending = _pending_interrupts(snapshot)
                if isinstance(graph_input, Command):
                    if not pending:
                        raise ValueError("No pending interrupt exists for this thread")
                    graph_input = self._validate_resume(graph_input.resume, pending)
                elif pending:
                    raise ValueError("This thread is interrupted; use aresume() to continue")
            elif isinstance(graph_input, Command):
                raise ValueError("Resume requires an enabled checkpointer")
            return await atrace_workflow_execution(
                lambda value: graph.ainvoke(value, config=config, context=context),
                flow_run_id=flow_run_id,
                inputs=inputs,
                initial_state=graph_input,
            )
        finally:
            self._active_threads.discard(thread_id)

    async def aresume(
        self,
        *,
        thread_id: str,
        value: Any,
        flow_run_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> State:
        flow_run_id = str(flow_run_id or uuid4().hex[:12])
        result = await self._ainvoke(
            Command(resume=value),
            flow_run_id=flow_run_id,
            inputs={"thread_id": thread_id, "resume": value},
            thread_id=thread_id,
            context=self.build_runtime_context(context),
        )
        self._save_result(result, flow_run_id=flow_run_id)
        return result

    def _save_result(self, result: State, *, flow_run_id: str) -> None:
        public_output = {
            field: result.get(field)
            for field in self.output_fields()
        }
        if self.save_output and any(value is not None for value in public_output.values()):
            try:
                import json

                self.settings.report_output_path.write_text(
                    json.dumps(public_output, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
                logger.info(
                    "Report saved | flow_run_id=%s | output_path=%s",
                    flow_run_id,
                    self.settings.report_output_path,
                )
            except OSError as exc:
                logger.warning(
                    "Report save failed | flow_run_id=%s | output_path=%s | error=%s",
                    flow_run_id,
                    self.settings.report_output_path,
                    exc,
                )

    def kickoff(
        self,
        inputs: dict[str, Any],
        flow_run_id: str | None = None,
        *,
        thread_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> State:
        """Synchronous boundary for CLI callers; async servers should use akickoff."""
        return asyncio.run(
            self.akickoff(
                inputs,
                flow_run_id=flow_run_id,
                thread_id=thread_id,
                context=context,
            )
        )
