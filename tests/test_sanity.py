from latest_ai_development.config.settings import get_graph_config, normalize_graph_config
from latest_ai_development.config import validators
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
