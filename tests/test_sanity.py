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
