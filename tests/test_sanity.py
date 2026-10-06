import asyncio
from types import SimpleNamespace

import pytest

from latest_ai_development.config import validators
from latest_ai_development.config.settings import get_graph_config, normalize_graph_config
from latest_ai_development.graph.state import OUTPUT_FIELDS
from latest_ai_development.workflow import LatestAiDevelopmentWorkflow


def test_langgraph_template_exposes_runtime_contract():
    workflow = LatestAiDevelopmentWorkflow()
    assert set(workflow.required_inputs()).issubset(workflow.input_fields())
    assert workflow.final_output_field in workflow.output_fields()


def test_langgraph_template_has_expected_graph_structure():
    graph_config = get_graph_config()

    nodes = set(graph_config["nodes"])
    assert graph_config["entry_point"] in nodes
    assert graph_config["final_output_field"] in OUTPUT_FIELDS

    for edge in graph_config.get("edges", []):
        assert edge["from"] in nodes
        assert edge["to"] == "END" or edge["to"] in nodes


def test_normalize_graph_config_preserves_explicit_final_output_field():
    graph_config = normalize_graph_config(
        {
            "graph": {
                "entry_node": "start",
                "final_output_field": "explicit_response",
                "nodes": [],
            }
        }
    )

    assert graph_config["final_output_field"] == "explicit_response"


def test_normalize_graph_config_infers_final_output_field_from_single_output_mapping():
    graph_config = normalize_graph_config(
        {
            "graph": {
                "entry_node": "start",
                "nodes": [],
                "output_mapping": {"response": "final_response"},
            }
        }
    )

    assert graph_config["final_output_field"] == "final_response"


def test_normalize_graph_config_infers_final_output_field_from_single_output_schema():
    graph_config = normalize_graph_config(
        {
            "graph": {
                "entry_node": "start",
                "nodes": [],
                "output_schema": {"final_response": {"type": "string"}},
            }
        }
    )

    assert graph_config["final_output_field"] == "final_response"


def test_agent_config_allows_autonomous_agent_without_reads_state(monkeypatch):
    monkeypatch.setattr(
        validators,
        "get_agents_config",
        lambda: {
            "agents": {
                "metadata_retrieval_agent": {
                    "role": "Metadata retrieval agent",
                    "provider": "openai",
                    "model": "gpt-4.1-mini",
                    "prompt": "Retrieve the latest metadata.",
                    "reads_state": [],
                    "writes_state": ["normalized_feedback"],
                    "output_field": "normalized_feedback",
                    "tools": [],
                    "mcp_servers": [],
                }
            }
        },
    )
    monkeypatch.setattr(
        validators,
        "get_models_config",
        lambda: {
            "default_provider": "openai",
            "default_model": "gpt-4.1-mini",
            "providers": {"openai": {"chat_model": "gpt-4.1-mini"}},
        },
    )
    monkeypatch.setattr(validators, "get_tools_config", lambda: {"tools": {}})
    monkeypatch.setattr(validators, "get_mcp_config", lambda: {"servers": {}})

    validators._validate_agents_config()


def test_agent_model_profile_overrides_and_fallback(monkeypatch):
    from types import SimpleNamespace

    from latest_ai_development.llm import llm_factory, model_settings

    monkeypatch.setattr(model_settings, "get_models_config", lambda: {
        "default_provider": "openai", "default_model": "configured-default",
        "providers": {"openai": {"chat_model": "configured-default",
                                  "fallback": {"chat_model": "configured-fallback"}}},
    })
    monkeypatch.setattr(model_settings, "get_settings", lambda: SimpleNamespace(
        openai_api_key="offline-placeholder", openai_api_key_secret=""))
    monkeypatch.setattr(model_settings, "SecretsManager", lambda: None)
    profile = {"primary": {"modelId": "gpt-4.1-mini", "generationDefaults": {
        "temperature": 0, "topP": 0.2, "maxOutputTokens": 5000,
        "presencePenalty": 0.4, "frequencyPenalty": -0.3,
    }}, "fallback": {"modelId": "gpt-4.1-nano", "generationDefaults": {"temperature": 0.1}}}
    primary, fallbacks = model_settings.get_agent_model_settings({"model": profile})
    assert primary.provider == "openai"
    assert primary.model == "gpt-4.1-mini"
    assert (primary.temperature, primary.top_p, primary.max_tokens) == (0, 0.2, 5000)
    assert fallbacks[0].model == "gpt-4.1-nano"
    assert fallbacks[0].provider == "openai"
    assert fallbacks[0].temperature == 0.1
    captured = {}
    monkeypatch.setattr(llm_factory, "ChatOpenAI", lambda **kwargs: captured.update(kwargs))
    llm_factory.LLMFactory().create(primary)
    assert captured["top_p"] == 0.2
    assert captured["presence_penalty"] == 0.4
    assert captured["frequency_penalty"] == -0.3
    assert captured["max_completion_tokens"] == 5000
    assert model_settings.get_agent_model_settings({"model": dict(profile, fallback=None)})[1] == []
    _, configured_fallbacks = model_settings.get_agent_model_settings({"model": "gpt-4.1-mini"})
    assert configured_fallbacks[0].model == "configured-fallback"


def test_nested_agent_model_contract_validation(monkeypatch):
    import pytest

    agent = {"role": "Responder", "prompt": "Respond.", "reads_state": [],
             "writes_state": ["final_response"], "output_field": "final_response",
             "model": {"primary": {"modelId": "gpt-4.1-mini", "generationDefaults": {}},
                       "fallback": {"modelId": "gpt-4.1-nano"}}}
    monkeypatch.setattr(validators, "get_agents_config", lambda: {"agents": {"responder": agent}})
    monkeypatch.setattr(validators, "get_models_config", lambda: {
        "default_provider": "openai", "default_model": "default",
        "providers": {"openai": {"chat_model": "default"}},
    })
    monkeypatch.setattr(validators, "get_tools_config", lambda: {"tools": {}})
    monkeypatch.setattr(validators, "get_mcp_config", lambda: {"servers": {}})
    validators._validate_agents_config()
    agent["model"]["primary"].pop("modelId")
    with pytest.raises(ValueError, match="primary.modelId is required"):
        validators._validate_agents_config()


@pytest.mark.parametrize("execution_mode", ["sync", "async"])
@pytest.mark.parametrize("outcome", [
    "primary_success", "fallback_success", "both_fail", "fallback_disabled",
])
def test_agent_node_executes_configured_fallback(monkeypatch, execution_mode, outcome):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from latest_ai_development.llm import model_settings
    from latest_ai_development.nodes import agent_node_builder as builder

    config = {
        "role": "Responder", "prompt": "Return an answer.", "reads_state": [],
        "writes_state": ["final_response"], "output_field": "final_response",
        "model": {
            "primary": {"modelId": "primary", "generationDefaults": {}},
            "fallback": {"modelId": "fallback", "generationDefaults": {"temperature": 0.1}},
        },
    }
    if outcome == "fallback_disabled":
        config["model"]["fallback"] = None
    monkeypatch.setattr(builder, "_get_agent_config", lambda _: config)
    monkeypatch.setattr(builder, "get_tools_for_node", lambda _: [])
    monkeypatch.setattr(model_settings, "get_models_config", lambda: {
        "default_provider": "openai", "default_model": "primary",
        "providers": {"openai": {"chat_model": "primary"}},
    })
    monkeypatch.setattr(model_settings, "get_settings", lambda: SimpleNamespace(
        openai_api_key="offline-placeholder", openai_api_key_secret=""))
    monkeypatch.setattr(model_settings, "SecretsManager", lambda: None)
    created = []

    def create_model(factory, settings):
        created.append(settings)
        return FakeListChatModel(responses=[settings.model])

    monkeypatch.setattr(builder.LLMFactory, "create", create_model)
    attempts = []
    original_call = FakeListChatModel._call

    def call(model, *args, **kwargs):
        name = model.responses[0]
        attempts.append(name)
        if outcome in {"both_fail", "fallback_disabled"} or (
            outcome == "fallback_success" and name == "primary"
        ):
            raise RuntimeError(f"{name} unavailable")
        return original_call(model, *args, **kwargs)

    monkeypatch.setattr(FakeListChatModel, "_call", call)
    node = builder.AgentNodeBuilder.build(
        node_id="Respond", agent_id="responder", execution_mode=execution_mode,
    )
    expected_models = [("openai", "primary")]
    if outcome != "fallback_disabled":
        expected_models.append(("openai", "fallback"))
        assert created[1].temperature == 0.1
    assert [(settings.provider, settings.model) for settings in created] == expected_models

    def invoke():
        return node({}) if execution_mode == "sync" else asyncio.run(node({}))

    if outcome in {"both_fail", "fallback_disabled"}:
        error = "fallback unavailable" if outcome == "both_fail" else "primary unavailable"
        with pytest.raises(RuntimeError, match=error):
            invoke()
    else:
        expected = "primary" if outcome == "primary_success" else "fallback"
        assert invoke() == {"final_response": expected}
    expected_attempts = ["primary"]
    if outcome in {"fallback_success", "both_fail"}:
        expected_attempts.append("fallback")
    assert attempts == expected_attempts


def test_normalization_preserves_checkpoint_settings_and_interaction_overrides():
    graph = {
        "entry_node": "Ask", "final_output_field": "final_response",
        "persistence": {"enabled": True, "backend": "memory"},
        "execution": {"resume_enabled": True},
        "runtime_context": {"defaults": {"region": "Europe"}},
        "nodes": [{"node_id": "Ask", "node_type": "agent", "agent_name": "asker",
                   "metadata": {"user_interaction": {
                       "kind": "approval", "prompt_field": "clarification_question",
                       "response_field": "human_decision"}}}],
    }
    normalized = normalize_graph_config({"graph": graph})
    for key in ("persistence", "execution", "runtime_context"):
        assert normalized[key] == graph[key]
    assert normalized["nodes"]["Ask"]["runtime_override"] is True


def test_interaction_wrapper_may_write_the_human_response(monkeypatch):
    def ask(state):
        return {"final_response": state["user_input"], "human_decision": "approve"}

    graph = normalize_graph_config({"graph": {
        "entry_node": "Ask", "end_nodes": ["Ask"], "final_output_field": "final_response",
        "nodes": [{"node_id": "Ask", "node_type": "agent", "agent_name": "asker",
                   "reads_state": ["user_input"],
                   "writes_state": ["final_response", "human_decision"],
                   "metadata": {"user_interaction": {
                       "kind": "approval", "prompt_field": "final_response",
                       "response_field": "human_decision"}}}],
        "edges": [], "conditional_edges": [],
    }})
    monkeypatch.setattr(validators, "get_graph_config", lambda: graph)
    monkeypatch.setattr(validators, "get_agents_config", lambda: {"agents": {
        "asker": {"reads_state": ["user_input"], "writes_state": ["final_response"]}}})
    monkeypatch.setattr(validators, "NODE_REGISTRY", {"Ask": ask})
    monkeypatch.setattr(validators, "ROUTER_REGISTRY", {})
    validators._validate_graph_config()


def test_graph_invocation_preserves_internal_initial_state(monkeypatch):
    import asyncio

    from latest_ai_development.graph import graph_builder

    def respond(state):
        return {"final_response": str(state["urgency_score"])}

    monkeypatch.setattr(graph_builder, "get_graph_config", lambda: {
        "entry_point": "Respond", "final_output_field": "final_response",
        "nodes": {"Respond": {"type": "deterministic"}},
        "edges": [{"from": "Respond", "to": "END"}],
        "conditional_edges": [],
    })
    monkeypatch.setattr(graph_builder, "NODE_REGISTRY", {"Respond": respond})
    graph = graph_builder.GraphBuilder.build()
    result = asyncio.run(graph.ainvoke({"user_input": "hello", "urgency_score": 0}))
    assert result["final_response"] == "0"
