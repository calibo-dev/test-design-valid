# LangGraph Python Template

Configuration-driven LangGraph template with a FastAPI endpoint, reusable agent
runtime, deterministic nodes, conditional routing, model fallback, tool loading,
and optional LangSmith tracing.

## Runtime Contract

The template separates workflow configuration from stable runtime code:

- `config/agents.yaml` defines agent roles, prompts, concrete providers and model
  names, state access, outputs, and tool/MCP assignments.
- `config/tools.yaml` defines tool behavior, factory references and connection names.
- `config/connection.yml` defines named non-secret connector settings.
- `config/settings.py` resolves named connections without loading connector dependencies.
- The owning connector skill generates `tools/connection.py` only when required.
- `config/mcp.yaml` defines MCP server transports and connection metadata.
- `config/graph_config.yaml` defines nodes, entry/end nodes, direct edges,
  conditional routes, tracing, and the final output field.
- `graph/state.py` explicitly declares LangGraph `InputState`, `State`, and
  `OutputState` schemas, reducers, required inputs, and defaults.
- `nodes/agent_node_builder.py` builds every configured agent through one runtime
  path.
- `nodes/workflow_nodes.py` contains direct deterministic functions plus the
  allowlisted node and router registries.
- `graph/graph_builder.py` compiles the configuration into a `StateGraph`.
- `tools/tool_registry.py` resolves tools assigned to configured graph nodes.
- `tests/test_template.py` verifies the reusable contract without naming sample
  agents or requiring generated test rewrites.

See `approach.md` for the refactor rationale, ownership rules, and generated-file
targets.

## Tracing

When LangSmith tracing is enabled, workflow traces default to the public fields
exported as `INPUT_FIELDS` and `OUTPUT_FIELDS` in `graph/state.py`. This keeps
renamed request fields and full public responses visible without tracing arbitrary
internal state. Native LangGraph node, model and tool spans keep their hierarchy.

Workflow trace metadata records `execution_status` and, on exceptions,
`error_type` and `error_category`. These describe execution, not a returned
business outcome. Exceptions keep their original traceback and propagate normally;
a failed invocation does not fabricate returned state or an `error_count` of zero.
Configure `tracing.workflow` in `graph_config.yaml` to override field mappings,
names or tags. Input paths start with `inputs.`, for example `inputs.user_question`.

## Agent Configuration

### Enabled feedback example

The shipped customer-feedback workflow uses the built-in runtime features:

| Component | Enabled features |
| --- | --- |
| Every agent node | Per-node conversation memory, todo middleware, and summarization |
| Outer graph | In-memory checkpoints and clarification/approval resume while the process is running |

The example uses an in-memory checkpointer. Start the application with one worker;
thread memory and pending interrupts are lost when that process restarts. Agents
summarize once their histories reach 4,000 tokens, retaining 10 recent messages;
short conversations will not trigger summarization. Memory is separate for each
node, even when nodes participate in the same customer thread.

Use your existing provider configuration and credentials when running the API.
For manual testing, send these JSON bodies to `POST /ask`:

```json
{"thread_id": "feedback-demo", "user_input": "My order arrived broken. Can customer service help?"}
```

```json
{"thread_id": "feedback-demo", "user_input": "The replacement also arrived broken. Please help."}
```

The same thread reuses each agent node's history and todo state;
its prompt instructs it to create tasks for each new request. Use a different
thread ID to start an isolated conversation. Completed requests share memory only
while the same application process is running.

To exercise human review, submit high-risk feedback such as
`{"thread_id":"review-demo","user_input":"The product caused an injury and is unsafe."}`.
When the response reports an interrupt, send this body to `POST /resume` before
restarting the app:

```json
{"thread_id": "review-demo", "value": {"decision": "approved", "response": "Customer service will review your safety concern."}}
```

Unclear feedback can instead trigger clarification; resume that interrupt with
`{"thread_id":"clarify-demo","value":{"response":"The delivery was late, but the product works."}}`
using the thread ID from the original request. Routing depends on the actual
classifier result. Internal messages and todos are kept in process memory;
they are deliberately excluded from public responses. Todo middleware tracks
the policy agent's work; graph routing remains controlled by graph configuration.

Run `uv run pytest -q tests/test_runtime_features.py` for offline tests, including
the shipped graph's recovery, appreciation, clarification, and human-review paths
with local deterministic models. Those tests also
exercise summarization with a lower test threshold; no provider credentials or
external model calls are needed.

### Agent middleware and conversation memory

Every agent node automatically receives conversation memory, todo middleware,
and summarization. No per-agent feature settings are required. Todo middleware supplies the framework's
`write_todos` tool; it supports planning, not graph routing or guaranteed task
completion. Summarization uses the agent's primary model when its history reaches
4,000 tokens and keeps 10 recent messages. Completed messages and todos are
retained for that graph node and thread. Each node has its own
history even when multiple nodes reference the same agent configuration.

The existing logging/model-fallback middleware remains composed with these
features. Summary calls are additional model calls; summaries are
lossy and do not replace structured business state or required input validation.

Agent memory requires the internal state channel:

```python
from typing import Annotated, Any
from latest_ai_development.graph.memory import merge_agent_memory

# Keep this declaration in the generated State, not InputState or OutputState.
agent_memory: Annotated[dict[str, dict[str, Any]], merge_agent_memory]
```

The parent graph owns memory snapshots; no second agent saver or session
dictionary is created. The reducer merges distinct node snapshots, so parallel
nodes do not overwrite each other's history. Do not reset this channel in
`state_defaults()` on every new input. State inputs remain explicitly selected
by each node's `reads_state`. Different
threads remain isolated. There is no automatic long-term/cross-thread fact store.

Only completed agent turns are stored by this wrapper. Use graph-level human
interrupt nodes for approval/resume; interrupting the internal tool loop of a
wrapped agent is not supported by this memory mechanism. A failed agent call
does not commit its partial message history. As with any replayable workflow,
external tool side effects need their own idempotency policy.

### Checkpoint lifecycle

The runtime always uses an in-process checkpointer. Enable `/resume` for graphs
with interrupts in `graph_config.yaml`:

```yaml
execution:
  resume_enabled: true
```

The compiled graph retains checkpoints in its process. FastAPI lifespan and the
CLI create one workflow instance and close it on shutdown. Thread memory and
pending interrupts are lost on restart. Run one worker when continuing a thread
across requests; separate workers do not share checkpoints.

Reuse the response's `thread_id` for the same conversation. New input starts a
new graph turn; it preserves agent history but applies normal business
state defaults. Resume an interrupted run through `/resume` (or `aresume`) on the
same thread instead of submitting a new `/ask` input. The runtime rejects a new
turn while an interrupt is pending, unknown/already-consumed resumes, and
simultaneous requests to the same thread in one workflow instance. Different
threads may execute concurrently. Thread IDs are application identifiers, not an
authorization mechanism; hosting applications must enforce their own access rules.

Each agent in `agents.yaml` declares its role, model configuration, state access patterns, and tool assignments:

- `role`: Describes the agent's purpose
- `model`: Primary and optional fallback model definitions
- `reads_state`: List of state fields the agent reads as input
- `writes_state`: List of state fields the agent writes as output
- `output_mapping`: Map workflow response fields to state fields (for structured responses)
- `tools`: List of configured tool names (from `tools.yaml`)
- `mcp_servers`: List of MCP server names (from `mcp.yaml`)

Tool-backed agents list configured tool names in `tools`. Separate connection
settings from tool behavior in `config/connection.yml` and `config/tools.yaml`.

The registry resolves `connection_name` and passes the tool factory its exact
`tool_name` and resolved `tool_config` using the existing factory signature.
Multiple tools can reference the same connection while retaining their own
purpose and guidelines. Startup rejects missing references and mixed inline/named
settings. Existing tools without `connection_name` retain their factory behavior.
Migrate older entries containing both `connection_name` and inline settings by
moving `connector` and `configuration` to the named connection.

Generic named-connection resolution lives in `config/settings.py`. The base template
has no `tools/connection.py`. When an approved workflow assigns a connector, its
owning skill generates the connector-specific connection module and tool module
from assets, updates the named connection and factory mappings, and adds its
runtime dependencies, environment examples and documentation. Tool-free workflows
need no connection module. Credentials remain in environment variables or the
configured secrets manager, never in either YAML file.

MCP servers are declared separately in `config/mcp.yaml`:

```yaml
servers:
  catalog:
    transport: streamable_http
    url: https://mcp.example.com/mcp
    headers:
      Authorization: ${MCP_CATALOG_AUTHORIZATION}
```

Supported configuration transports are `stdio`, `sse`, and `streamable_http`.
This POC validates MCP declarations and agent references. Until an MCP adapter is
added to the reusable runtime, startup validation rejects non-empty agent
`mcp_servers` assignments instead of silently ignoring them.

For structured agent responses, replace `output_field` with an `output_mapping`.
The runtime builds a Pydantic response schema from the mapping; keys are structured
response fields and values are workflow state fields:

```yaml
writes_state:
  - sentiment
  - confidence
output_mapping:
  classification: sentiment
  score: confidence
```

## Graph Configuration

Declare graph-wide state explicitly in `graph/state.py`. `Required` controls the
public API requirement, `Annotated` attaches reducers, and `state_defaults()`
provides isolated defaults for each run. Define `InputState`, `OutputState`, and
`State` (combining both) with exact field names and types.

Agent nodes reference an entry from `agents.yaml`:

Every deterministic node exposes its operation contract in configuration. Its
node ID selects the direct Python callable from `NODE_REGISTRY`. All deterministic
nodes declare `reads_state`, `writes_state`, and optional `metadata` describing
parameters and behavior.

`operation_type`, `description`, and `metadata.parameters` are descriptive,
requirement-derived metadata. They are available to validation and workflow UIs
but are not executed by the graph runtime. This keeps one consistent
implementation path for input validation, routing calculations, custom algorithms,
and every other deterministic node.

Configure nodes, edges, conditional routing, and output mappings in `graph_config.yaml`.

Configuration validation requires operation metadata and declared state fields
for every deterministic node, plus an exact callable under the same node ID in
`NODE_REGISTRY`. Each direct function returns a partial state update.

Use direct edges for unconditional execution in `graph_config.yaml`.

Use a state field and path map for ordinary conditional routing:

Conditional edges use a `decision_field` referencing a state field, or a
`ROUTER_REGISTRY` key when routing depends on multiple state fields.

A registered router is ordinary testable Python and may evaluate several state
fields.

Keep all destinations in YAML so topology remains visible to configuration
validation and workflow UIs. A node must not mix outgoing mechanisms.

Use `Command(update=..., goto=...)` when a node must atomically update state and
choose its next destination. The corresponding `NODE_REGISTRY` callable returns
the command with both update and destination. Declare all possible destinations in
`command_destinations` so graph visualization and validation know the topology.

Use `Send` only for dynamic fan-out, where the number of worker invocations is
known at runtime rather than design time. The registered router returns one `Send`
per work item; destinations declared in YAML are used for validation.

Per-request dependencies and configuration belong in LangGraph runtime context,
not persisted workflow state. Define default values under `runtime_context` and
override them through the API request's `context` object. A node that needs these
values accepts a second `runtime` argument and reads `runtime.context["values"]`:

```yaml
runtime_context:
  defaults:
    locale: en-US
```

```python
def node(state: State, runtime: Runtime[RuntimeContext]) -> dict[str, str]:
    locale = runtime.context["values"]["locale"]
    return {"draft_response": render(state, locale=locale)}
```

Ordinary nodes remain one-argument callables. These advanced features are
independent and opt-in; subgraphs are intentionally outside the current template
contract.

## API

Request:

```http
POST /ask
Content-Type: application/json

{"thread_id": "<thread-id>", "context": {"locale": "en-US"}}
```

Response:

```json
{
  "thread_id": "<thread-id>",
  "status": "completed",
  "final_response": "...",
  "interrupts": []
}
```

The FastAPI path awaits `graph.ainvoke()` and never blocks the event loop with a
synchronous graph call. The graph uses an in-process checkpointer.
When the workflow declares a public `status` output, the API preserves it and
reports `completed` or `interrupted` in `execution_status` on both endpoints.
Fully automatic graphs expose only `/ask`. A graph that deliberately uses
LangGraph interrupts can set `execution.resume_enabled: true` to expose `/resume`
and continue a saved thread.
FastAPI lifespan validates configuration and compiles one reusable workflow at
startup, then closes graph and registered tool resources during shutdown.

Health endpoint: `GET /health`.

## Configuration

Provider defaults live in `config/models.yaml`. Each agent uses `model.primary`
and optional `model.fallback` sections in `config/agents.yaml`, matching the
LangChain stage model structure. Each supplied section requires `modelId` and
accepts optional `provider` and `generationDefaults`.

Set `PROVIDER` to select the runtime provider for the whole workflow; it
overrides agent YAML provider values. When unset, existing agent/provider YAML
defaults continue to apply. A fallback inherits the primary provider unless it
supplies its own. Generation overrides
support `temperature`, `topP`, and `maxOutputTokens`, plus `presencePenalty` and
`frequencyPenalty` for OpenAI. Other profile fields are accepted as metadata;
they do not configure runtime safety or structured output.

Omitting `model.fallback` keeps the configured provider fallback. Set
`model.fallback: null` to disable it for one agent. Legacy scalar `provider` and
`model` entries remain supported.

For LiteLLM, set `PROVIDER=LITELLM` and configure each gateway alias in
`providers.litellm.models` in `config/models.yaml`:

```yaml
providers:
  litellm:
    models:
      OpenAI-Test-Model-9:
        config_name: LiteLLM-Configuration-Demo
        auth: LiteLLM_Configuration_Demo_SECRET
        litellm_api_base: https://ai-gateway.devtools.ibdp.calibo.com
        parameters: {}
```

The coding payload converter reads `model.primary.aiGatewayConfigDetail.name`
and produces `config_name` and `auth`. For `LiteLLM-Configuration-Demo`, these
are `LiteLLM-Configuration-Demo` and `LiteLLM_Configuration_Demo_SECRET`.
The template consumes these normalized fields; it does not parse raw model profiles.

Set `LiteLLM_Configuration_Demo_SECRET` in the environment to the secret-store
secret name. This reference is copied unchanged from the normalized model
profile. The API key is retrieved through the configured secret manager.
If that environment reference is unset or empty, `API_KEY_SECRET` is used;
when `API_KEY_SECRET` is absent, `LITELLM_API_KEY_SECRET` is the fallback.
A selected secret lookup failure does not try another credential.
`LITELLM_API_KEY` is not used as a direct-key override.

LiteLLM generation settings are managed by the gateway profile. Profile
`maxOutputTokens` describes model capacity and is not a runtime override.
Temperature, top-p, token limits, penalties and response-format overrides are
not forwarded; provider defaults are not substituted. Only the exact model
alias, gateway base URL and retrieved API key are passed to ChatOpenAI.
LiteLLM does not support fallback models; omit agent fallback or set it to null.

Common environment variables:

- `PROVIDER`: runtime provider override, for example `LITELLM` or `OPENAI`.
- `API_KEY_SECRET`, `LITELLM_API_KEY_SECRET`: LiteLLM secret-name fallbacks.

- `OPENAI_API_KEY`, `ANTHROPICAI_API_KEY`, `GEMINIAI_API_KEY`,
  `BEDROCK_AI_API_KEY`, or `MICROSOFT_FOUNDRY_AI_API_KEY`.
- `CLOUD_PROVIDER`: empty for local mode, `AWS`, or `AZURE`.
- `AZURE_KEY_VAULT_URL` and `AWS_REGION`.
- `AWS_REGION_NAME`: Amazon Bedrock model region.
- `TRACING_BACKEND`: `NONE` or `LANGSMITH`.
- `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT`.
- `API_HOST`, `PORT`, and `API_ROOT_PATH`.
- `OUTPUT_DIR` and `REPORT_OUTPUT_FILE`.

## Running

```bash
uv sync --all-extras
uv run latest_ai_development
```

## Validation

```bash
uv sync --all-extras
uv run pytest -q
uv run ruff check src tests
uv run mypy src
uv run python -m compileall -q src tests
git diff --check
```

Startup validation rejects undefined agents or tools, invalid references,
undefined state reads/writes, unreachable nodes, paths without `END`, duplicate
edges, invalid route targets, and nodes that mix direct and conditional outgoing
routing.

## Extension Rules

For an ordinary agent addition, update only:

1. `config/agents.yaml`.
2. `config/graph_config.yaml`.
3. `graph/state.py` with the explicit typed workflow state.
4. A prompt file only when legacy file-based prompts are intentionally used;
   generated workflows normally keep prompts inline in `agents.yaml`.

The generated workflow should pass `tests/test_template.py` unchanged. The suite
derives its contract checks from configuration instead of hard-coding workflow
agent names.

Do not edit `graph/graph_builder.py`, `nodes/agent_node_builder.py`,
`tools/tool_registry.py`, `workflow.py`, `main.py`, model fallback, or tracking for
ordinary generated workflows.
