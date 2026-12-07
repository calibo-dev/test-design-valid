"""Runtime feature tests use real graphs and deterministic local chat models."""
from __future__ import annotations

import asyncio
from operator import add
from types import SimpleNamespace
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import interrupt
from langsmith import tracing_context
from pydantic import Field

from latest_ai_development.graph.memory import merge_agent_memory


def test_fixed_parallel_branches_join_once_after_both_finish(monkeypatch):
    from latest_ai_development.graph import graph_builder

    class ParallelState(TypedDict, total=False):
        left: int
        right: int
        joined: int

    config = {
        "entry_point": "start", "final_output_field": "joined",
        "nodes": {name: {"type": "deterministic"}
                  for name in ("start", "left", "right", "join")},
        "edges": [
            {"from": "start", "to": "left"}, {"from": "start", "to": "right"},
            {"from": "left", "to": "join"}, {"from": "right", "to": "join"},
            {"from": "join", "to": "END"},
        ],
    }
    visits = []

    def join(state):
        visits.append((state["left"], state["right"]))
        return {"joined": state["left"] + state["right"]}

    monkeypatch.setattr(graph_builder, "get_graph_config", lambda: config)
    monkeypatch.setattr(graph_builder, "State", ParallelState)
    monkeypatch.setattr(graph_builder, "OutputState", ParallelState)
    monkeypatch.setattr(graph_builder, "NODE_REGISTRY", {
        "start": lambda state: {}, "left": lambda state: {"left": 2},
        "right": lambda state: {"right": 3}, "join": join,
    })
    graph = graph_builder.GraphBuilder.build()
    result = asyncio.run(graph.ainvoke({}, {"configurable": {"thread_id": "parallel-join"}}))

    assert result["joined"] == 5
    assert visits == [(2, 3)]


@pytest.mark.parametrize("config", [
    {"edges": [
        {"from": "start", "to": "left"}, {"from": "start", "to": "right"},
        {"from": "left", "to": "join"}, {"from": "right", "to": "other"},
    ]},
    {"edges": [
        {"from": "start", "to": "left"}, {"from": "start", "to": "right"},
        {"from": "left", "to": "join"}, {"from": "right", "to": "join"},
    ], "conditional_edges": [{"from": "right"}]},
])
def test_unsupported_parallel_shape_is_rejected(config):
    from latest_ai_development.graph.graph_builder import GraphBuilder

    with pytest.raises(ValueError, match="Unsupported parallel"):
        GraphBuilder._parallel_barriers(config)


def test_configured_recursion_limit_bounds_workflow(feedback_example):
    from langgraph.errors import GraphRecursionError

    async def run():
        flow = feedback_example()
        flow.graph_config.setdefault("execution", {})["recursion_limit"] = 1
        await flow.astart()
        try:
            with pytest.raises(GraphRecursionError):
                await flow.akickoff({"user_input": "My item is broken."}, thread_id="bounded")
        finally:
            await flow.aclose()

    asyncio.run(run())


class TurnCountModel(BaseChatModel):
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "local-turn-counter"

    def bind_tools(self, tools: Any, **kwargs: Any) -> TurnCountModel:
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        count = sum(isinstance(message, HumanMessage) for message in messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=str(count)))])


class FeedbackExampleModel(TurnCountModel):
    """Exercise the shipped graph and middleware without provider credentials."""

    bound_tools: list[dict[str, Any]] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> FeedbackExampleModel:
        return self.model_copy(update={
            "bound_tools": [convert_to_openai_tool(tool) for tool in tools],
        })

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        latest = next(message for message in reversed(messages)
                      if isinstance(message, HumanMessage))
        feedback = str(latest.content).lower()
        names = {tool["function"]["name"] for tool in self.bound_tools}
        if "write_todos" in names and isinstance(messages[-1], HumanMessage):
            name = "write_todos"
            values = {"todos": [{"content": "Review current draft and claims",
                                  "status": "completed"}]}
        elif "SentimentClassifierResponse" in names:
            name = "SentimentClassifierResponse"
            sentiment = "unclear" if "uncertain" in feedback else "positive"
            if "customer clarification:" in feedback:
                sentiment = "positive"
            elif "broken" in feedback or "unsafe" in feedback:
                sentiment = "negative"
            values = {"sentiment": sentiment, "confidence": "0.95", "reason": "Local test"}
        elif "PolicyAdvisorResponse" in names:
            name = "PolicyAdvisorResponse"
            values = {"policy_guidance": "No unsupported promises.",
                      "customer_response": "Customer service can help."}
        else:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Thank you."))])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content="", tool_calls=[{"name": name, "args": values, "id": "local-response"}],
        ))])


@pytest.fixture
def feedback_example(monkeypatch):
    from copy import deepcopy

    from latest_ai_development import workflow
    from latest_ai_development.config.settings import get_graph_config
    from latest_ai_development.config.validators import validate_configuration
    from latest_ai_development.graph import graph_builder
    from latest_ai_development.llm import model_settings
    from latest_ai_development.nodes.agent_node_builder import LLMFactory

    monkeypatch.setattr(model_settings.SecretsManager, "get_secret", lambda *_: "offline-test")
    validate_configuration()
    config = deepcopy(get_graph_config())
    assert "persistence" not in config
    monkeypatch.setattr(workflow, "get_graph_config", lambda: config)
    monkeypatch.setattr(graph_builder, "get_graph_config", lambda: config)
    monkeypatch.setattr(LLMFactory, "create", lambda *_: FeedbackExampleModel())
    return workflow.LatestAiDevelopmentWorkflow


def test_shipped_feedback_graph_retains_memory_and_todos_in_process(feedback_example):
    async def run():
        flow = feedback_example()
        await flow.astart()
        try:
            await flow.akickoff({"user_input": "My item is broken."}, thread_id="customer")
            await flow.akickoff({"user_input": "It is still broken."}, thread_id="customer")
            snapshot = await flow.get_graph().aget_state(
                {"configurable": {"thread_id": "customer"}})
            memory = snapshot.values["agent_memory"]
            assert sum(isinstance(message, HumanMessage) for message in
                       memory["classify_sentiment"]["messages"]) == 2
            assert sum(isinstance(message, HumanMessage) for message in
                       memory["service_recovery_response"]["messages"]) == 2
            assert memory["policy_guidance"]["todos"][0]["status"] == "completed"
            await flow.akickoff({"user_input": "Great service!"}, thread_id="other")
            other = await flow.get_graph().aget_state({"configurable": {"thread_id": "other"}})
            assert set(other.values["agent_memory"]) == {
                "classify_sentiment", "appreciation_response",
            }
        finally:
            await flow.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("feedback,value", [
    ("I am uncertain.", {"response": "Great service, I am happy."}),
    ("This product is unsafe.", {"decision": "approved", "response": "Reviewed safely."}),
])
def test_shipped_feedback_interrupt_resumes_in_process(feedback_example, feedback, value):
    async def run():
        flow = feedback_example()
        await flow.astart()
        try:
            result = await flow.akickoff({"user_input": feedback}, thread_id="review")
            assert result["__interrupt__"]
            result = await flow.aresume(thread_id="review", value=value)
            assert result["final_response"]
            snapshot = await flow.get_graph().aget_state(
                {"configurable": {"thread_id": "review"}})
            assert not snapshot.next
        finally:
            await flow.aclose()

    asyncio.run(run())


def test_clarification_answer_does_not_repeat_interrupt(feedback_example, monkeypatch):
    from latest_ai_development.nodes.agent_node_builder import LLMFactory

    class MixedFeedbackModel(FeedbackExampleModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            names = {tool["function"]["name"] for tool in self.bound_tools}
            if "SentimentClassifierResponse" not in names:
                return super()._generate(messages, stop, run_manager, **kwargs)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content="", tool_calls=[{
                    "name": "SentimentClassifierResponse",
                    "args": {
                        "sentiment": "mixed", "confidence": "0.95", "reason": "Mixed feedback",
                    },
                    "id": "mixed-classification",
                }],
            ))])

    monkeypatch.setattr(LLMFactory, "create", lambda *_: MixedFeedbackModel())

    async def run():
        flow = feedback_example()
        await flow.astart()
        try:
            first = await flow.akickoff(
                {"user_input": "The delivery was late but the product works."},
                thread_id="mixed-feedback",
            )
            assert first["__interrupt__"][0].value["kind"] == "clarification"
            second = await flow.aresume(
                thread_id="mixed-feedback",
                value={"response": "The late delivery bothered me most."},
            )
            assert not second.get("__interrupt__")
            assert second["final_response"]
            next_turn = await flow.akickoff(
                {"user_input": "Another mixed experience."}, thread_id="mixed-feedback",
            )
            assert next_turn["__interrupt__"][0].value["kind"] == "clarification"
        finally:
            await flow.aclose()

    asyncio.run(run())


@pytest.fixture(autouse=True)
def disable_external_tracing():
    with tracing_context(enabled=False):
        yield


def test_middleware_is_automatic_and_composes_with_logging(monkeypatch):
    from langchain.agents.middleware import SummarizationMiddleware, TodoListMiddleware

    from latest_ai_development.nodes import agent_node_builder as builder

    logging_middleware = object()
    primary = object()
    created = []
    monkeypatch.setattr(builder, "get_model_attempts", lambda *_: (object(), []))
    monkeypatch.setattr(builder, "ModelAttemptLoggingMiddleware", lambda _: logging_middleware)

    def create(_, settings):
        created.append(settings)
        return TurnCountModel()

    monkeypatch.setattr(builder.LLMFactory, "create", create)
    middleware = builder._build_middleware("writer", primary, [])
    assert middleware[0] is logging_middleware
    assert isinstance(middleware[1], TodoListMiddleware)
    assert isinstance(middleware[2], SummarizationMiddleware)
    assert created == [primary]


@pytest.mark.parametrize("problem,match", [
    ("missing", "must declare agent_memory"),
    ("reducer", "must use the merge_agent_memory reducer"),
    ("public", "must not be a public"),
])
def test_startup_rejects_unusable_agent_memory(monkeypatch, problem, match):
    from latest_ai_development.config import validators

    class TestState(TypedDict, total=False):
        agent_memory: Annotated[dict[str, dict[str, Any]], merge_agent_memory]

    class Missing(TypedDict):
        user_input: str

    class WrongReducer(TypedDict):
        agent_memory: dict[str, Any]

    monkeypatch.setattr(validators, "get_agents_config", lambda: {"agents": {"writer": {}}})
    monkeypatch.setattr(validators, "get_models_config", lambda: {})
    monkeypatch.setattr(validators, "_validate_tools_config", lambda: set())
    monkeypatch.setattr(validators, "_validate_mcp_config", lambda: set())
    state = {"missing": Missing, "reducer": WrongReducer}.get(problem, TestState)
    monkeypatch.setattr(validators, "State", state)
    if problem == "public":
        monkeypatch.setattr(validators, "InputState", TestState)
    with pytest.raises(ValueError, match=match):
        validators._validate_agents_config()


@pytest.fixture
def runtime(monkeypatch):
    from latest_ai_development import workflow
    from latest_ai_development.graph import graph_builder
    from latest_ai_development.nodes import agent_node_builder

    class TestState(TypedDict, total=False):
        user_input: str
        final_response: str
        agent_memory: Annotated[dict[str, dict[str, Any]], merge_agent_memory]

    class TestOutput(TypedDict):
        final_response: str

    config = {
        "graph_id": "runtime_feature_test", "entry_point": "first",
        "final_output_field": "final_response", "end_nodes": ["first"],
        "nodes": {"first": {"type": "agent", "agent": "writer"}},
        "edges": [{"from": "first", "to": "END"}],
    }
    agent = {"prompt": "Count user turns.", "reads_state": ["user_input"],
             "output_field": "final_response"}
    model = TurnCountModel()
    monkeypatch.setattr(graph_builder, "State", TestState)
    monkeypatch.setattr(graph_builder, "OutputState", TestOutput)
    monkeypatch.setattr(graph_builder, "get_graph_config", lambda: config)
    monkeypatch.setattr(graph_builder, "NODE_REGISTRY", {})
    monkeypatch.setattr(workflow, "get_graph_config", lambda: config)
    monkeypatch.setattr(workflow, "INPUT_FIELDS", ("user_input",))
    monkeypatch.setattr(workflow, "REQUIRED_INPUT_FIELDS", ("user_input",))
    monkeypatch.setattr(workflow, "OUTPUT_FIELDS", ("final_response",))
    monkeypatch.setattr(workflow, "state_defaults", lambda: {})
    monkeypatch.setattr(workflow, "get_settings", lambda: SimpleNamespace(log_level="WARNING"))
    monkeypatch.setattr(agent_node_builder, "_get_agent_config", lambda _: agent)
    monkeypatch.setattr(agent_node_builder, "get_agent_model_settings", lambda _: (None, []))
    monkeypatch.setattr(agent_node_builder, "_build_middleware", lambda *_: [])
    monkeypatch.setattr(agent_node_builder, "get_tools_for_node", lambda _: [])
    monkeypatch.setattr(agent_node_builder.LLMFactory, "create", lambda *_: model)
    return config, agent, workflow.LatestAiDevelopmentWorkflow, graph_builder, model


def test_agent_memory_is_automatic_and_thread_isolated(runtime):
    _, _, workflow_type, _, _ = runtime

    async def run():
        flow = workflow_type()
        await flow.astart()
        try:
            first = await flow.akickoff({"user_input": "hello"}, thread_id="one")
            second = await flow.akickoff({"user_input": "again"}, thread_id="one")
            other = await flow.akickoff({"user_input": "other"}, thread_id="two")
            assert first["final_response"] == other["final_response"] == "1"
            assert second["final_response"] == "2"
            assert "agent_memory" not in second
        finally:
            await flow.aclose()

    asyncio.run(run())


def test_parallel_agent_memory_updates_do_not_overwrite_each_other(runtime):
    config, _, workflow_type, graph_builder, _ = runtime
    config["nodes"] = {"entry": {"type": "deterministic"},
                       "left": {"type": "agent", "agent": "writer"},
                       "right": {"type": "agent", "agent": "writer"}}
    config["entry_point"] = "entry"
    config["end_nodes"] = ["left", "right"]
    config["edges"] = [{"from": "entry", "to": "left"},
                       {"from": "entry", "to": "right"},
                       {"from": "left", "to": "END"},
                       {"from": "right", "to": "END"}]
    # Both branches write this field; give this test state an explicit reducer.
    class ParallelState(TypedDict, total=False):
        user_input: str
        final_response: Annotated[str, add]
        agent_memory: Annotated[dict[str, dict[str, Any]], merge_agent_memory]

    graph_builder.State = ParallelState
    graph_builder.NODE_REGISTRY["entry"] = lambda _: {}

    async def run():
        flow = workflow_type()
        await flow.astart()
        try:
            await flow.akickoff({"user_input": "first"}, thread_id="parallel")
            await flow.akickoff({"user_input": "second"}, thread_id="parallel")
            snapshot = await flow.get_graph().aget_state(
                {"configurable": {"thread_id": "parallel"}},
            )
            memory = snapshot.values["agent_memory"]
            assert set(memory) == {"left", "right"}
            assert all(len(item["messages"]) == 4 for item in memory.values())
        finally:
            await flow.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(("schema", "invalid", "valid"), [
    ({"type": "boolean"}, "false", False),
    ({"type": "string", "json_schema": {"minLength": 1}}, "", "More detail"),
    ({"type": "object"}, "invalid", {}),
    ({"type": "string", "json_schema": {"type": ["string", "null"]}}, 1, None),
])
def test_resume_validates_against_pending_interaction_and_exposes_schema(
    runtime, monkeypatch, schema, invalid, valid,
):
    from httpx import ASGITransport, AsyncClient

    from latest_ai_development.main import app

    config, _, workflow_type, graph_builder, _ = runtime
    node = {
        "type": "deterministic",
        "metadata": {"user_interaction": {"response_field": "answer"}},
    }
    config.update(nodes={"first": node}, state_contract={"fields": {"answer": schema}})

    def ask(_):
        answer = interrupt({"question": "What is your answer?"})
        return {"final_response": repr(answer)}

    graph_builder.NODE_REGISTRY["first"] = ask

    async def run():
        flow = workflow_type()
        monkeypatch.setattr(app.state, "workflow", flow, raising=False)
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
                start = await api.post(
                    "/ask", json={"user_input": "Question", "thread_id": "review"}
                )
                assert start.status_code == 200, start.text
                payload = start.json()
                assert payload["status"] == "interrupted"
                pending, = payload["interrupts"]
                assert pending == {
                    "question": "What is your answer?",
                    "id": pending["id"],
                    "response_field": "answer",
                    "response_schema": schema.get("json_schema", {}) | {
                        "type": schema.get("json_schema", {}).get("type", schema["type"]),
                    },
                }

                bad = await api.post("/resume", json={"thread_id": "review", "value": invalid})
                assert bad.status_code == 422
                assert "answer" in bad.json()["detail"]
                resumed = await api.post("/resume", json={"thread_id": "review", "value": valid})
                assert resumed.status_code == 200, resumed.text
                assert resumed.json()["final_response"] == repr(valid)
        finally:
            await flow.aclose()

    asyncio.run(run())


def test_in_memory_interrupt_is_lost_on_runtime_recreation(runtime):
    config, _, workflow_type, graph_builder, _ = runtime
    config["nodes"] = {"first": {"type": "deterministic"}}

    def ask(_):
        decision = interrupt({"question": "Approve?"})
        return {"final_response": str(decision)}

    graph_builder.NODE_REGISTRY["first"] = ask

    async def run():
        first = workflow_type()
        await first.astart()
        try:
            result = await first.akickoff({"user_input": "review"}, thread_id="review")
            assert result["__interrupt__"]
            with pytest.raises(ValueError, match="interrupted"):
                await first.akickoff({"user_input": "overwrite"}, thread_id="review")
        finally:
            await first.aclose()
        second = workflow_type()
        await second.astart()
        try:
            with pytest.raises(ValueError, match="No pending interrupt"):
                await second.aresume(thread_id="review", value="approved")
        finally:
            await second.aclose()

    asyncio.run(run())


def test_in_memory_agent_history_is_lost_on_runtime_recreation(runtime):
    _, _, workflow_type, _, _ = runtime

    async def run():
        first = workflow_type()
        await first.astart()
        try:
            assert (await first.akickoff({"user_input": "one"}, thread_id="saved"))[
                "final_response"
            ] == "1"
        finally:
            await first.aclose()
        second = workflow_type()
        await second.astart()
        try:
            assert (await second.akickoff({"user_input": "two"}, thread_id="saved"))[
                "final_response"
            ] == "1"
        finally:
            await second.aclose()

    asyncio.run(run())


def test_summarization_runs_and_compressed_history_is_checkpointed(runtime, monkeypatch):
    from langchain.agents.middleware import SummarizationMiddleware

    from latest_ai_development.nodes import agent_node_builder

    _, _, workflow_type, _, _ = runtime
    summary_model = TurnCountModel()
    middleware = SummarizationMiddleware(
        model=summary_model, trigger=("messages", 4), keep=("messages", 2),
    )
    monkeypatch.setattr(agent_node_builder, "_build_middleware", lambda *_: [middleware])

    async def run():
        flow = workflow_type()
        await flow.astart()
        try:
            for index in range(5):
                await flow.akickoff({"user_input": f"turn {index}"}, thread_id="summary")
            snapshot = await flow.get_graph().aget_state(
                {"configurable": {"thread_id": "summary"}},
            )
            assert summary_model.seen
            messages = snapshot.values["agent_memory"]["first"]["messages"]
            assert len(messages) < 10
        finally:
            await flow.aclose()

    asyncio.run(run())


def test_todo_tool_updates_are_checkpointed(runtime, monkeypatch):
    from langchain.agents.middleware import TodoListMiddleware
    from langchain_core.messages import ToolMessage

    from latest_ai_development.nodes import agent_node_builder

    _, _, workflow_type, _, _ = runtime

    class TodoModel(TurnCountModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if isinstance(messages[-1], ToolMessage):
                return super()._generate(messages, stop, run_manager, **kwargs)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content="", tool_calls=[{"name": "write_todos", "id": "todo-call",
                                         "args": {"todos": [
                                             {"content": "Prepare answer", "status": "completed"},
                                         ]}}],
            ))])

    monkeypatch.setattr(agent_node_builder.LLMFactory, "create", lambda *_: TodoModel())
    monkeypatch.setattr(agent_node_builder, "_build_middleware", lambda *_: [TodoListMiddleware()])

    async def run():
        flow = workflow_type()
        await flow.astart()
        try:
            await flow.akickoff({"user_input": "plan"}, thread_id="todo")
            snapshot = await flow.get_graph().aget_state(
                {"configurable": {"thread_id": "todo"}},
            )
            assert snapshot.values["agent_memory"]["first"]["todos"] == [
                {"content": "Prepare answer", "status": "completed"},
            ]
        finally:
            await flow.aclose()

    asyncio.run(run())


def test_same_thread_requests_are_rejected_without_blocking_other_threads(runtime):
    config, _, workflow_type, graph_builder, _ = runtime
    config["nodes"] = {"first": {"type": "deterministic"}}

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def wait(state):
            entered.set()
            await release.wait()
            return {"final_response": state["user_input"]}

        graph_builder.NODE_REGISTRY["first"] = wait
        flow = workflow_type()
        await flow.astart()
        first = asyncio.create_task(flow.akickoff({"user_input": "one"}, thread_id="busy"))
        other = None
        try:
            await entered.wait()
            with pytest.raises(ValueError, match="already running"):
                await flow.akickoff({"user_input": "duplicate"}, thread_id="busy")
            other = asyncio.create_task(flow.akickoff({"user_input": "two"}, thread_id="other"))
            release.set()
            assert (await first)["final_response"] == "one"
            assert (await other)["final_response"] == "two"
        finally:
            release.set()
            await asyncio.gather(*[task for task in (first, other) if task is not None])
            await flow.aclose()

    asyncio.run(run())


def test_failed_invocation_releases_thread_guard(runtime):
    config, _, workflow_type, graph_builder, _ = runtime
    config["nodes"] = {"first": {"type": "deterministic"}}

    def respond(state):
        if state["user_input"] == "fail":
            raise ValueError("deliberate local failure")
        return {"final_response": state["user_input"]}

    graph_builder.NODE_REGISTRY["first"] = respond

    async def run():
        flow = workflow_type()
        await flow.astart()
        try:
            with pytest.raises(ValueError, match="deliberate local failure"):
                await flow.akickoff({"user_input": "fail"}, thread_id="retry")
            assert (await flow.akickoff({"user_input": "ok"}, thread_id="retry"))[
                "final_response"
            ] == "ok"
        finally:
            await flow.aclose()

    asyncio.run(run())
