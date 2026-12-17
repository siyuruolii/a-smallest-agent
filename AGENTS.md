# AGENTS.md

Architectural invariants, tech stack, and module boundaries for `a-smallest-agent`.

## Tech Stack

- **Runtime & Packaging**: Python 3.13 via `uv` (`pyproject.toml`), `pytest`, and `python-dotenv`.
- **Contracts**: `pydantic` v2 for tool schemas, config, events, session entries, memory, and trace records.
- **LLM Transport**: `openai.AsyncOpenAI` behind thin `llm/base.py::ProviderAdapter` (`AssistantEvent` narrow waist).
- **Execution**: Stateless async generator `runtime/loop.py` + `runtime/tool_pipeline.py`; stateful `harness.py` (`AgentHarness` context assembly, loop orchestration & persistence) behind `driver.py` (`chat` / `run_chat` / `TurnStream`) entry point for CLI and native-async `textual` TUI (no `thread=True` workers).
- **Guardrails**: Built from scratch (zero `langgraph`/`openhands`/`openclaw`/`PI`/Assistants APIs); credentials only via `.env`/env vars (`.env` and `.smallest-agent/` gitignored).

## Repository Boundaries & Dependency Order

Keep modules single-purpose and flat (max 1 subpackage layer). Detailed contracts live in [docs/agent-loop.md](docs/agent-loop.md), [docs/tools.md](docs/tools.md), and [docs/context-and-session.md](docs/context-and-session.md).

Strict one-way layering (lower layers never import higher layers):

`config.py` / `types.py` ← `llm/` & `tools/` ← `runtime/` & `session/` ← `harness.py` ← `driver.py` ← `ui/`

- `session/*.py` never imports `llm/`, `tools/`, `runtime/`, `harness.py`, `driver.py`, or `ui/`.
- `runtime/*.py` never imports `session/`, `harness.py`, `driver.py`, or `ui/` (`runtime/tracer.py` never imports `llm/` or `tools/`).
- `harness.py` never imports `driver.py` or `ui/`.
- `driver.py` never imports `ui/`, `llm/`, `tools/`, `runtime/`, `session/`, or `openai`; it delegates strictly through `harness.py`.
- `ui/*.py` never imports `openai`, `llm/`, `tools/`, `runtime/`, or `session/`; it interacts only via `driver.py`, `harness.py`, `config.py`, and `types.py`.

```text
src/smallest_agent/
├── config.py                  # AgentConfig (runtime, context-window & compaction settings)
├── types.py                   # Pydantic contracts, events, SessionEntry, DeterministicFacts & errors
├── llm/
│   ├── base.py                # ProviderAdapter protocol & ProviderError
│   ├── think_parser.py        # Streaming <think>...</think> state machine (+ reasoning_content)
│   ├── openai_adapter.py      # Thin AsyncOpenAI streaming transport, pre-stream retry & overflow detection
│   └── fake_adapter.py        # Deterministic scripted ProviderAdapter for offline tests
├── tools/
│   ├── base.py                # ToolDefinition, ToolPromptSpec, AgentTool, ToolContext, ToolExecutionOutput/Error
│   ├── registry.py            # Registration, static flat-schema guard & validation primitives
│   ├── calculator.py          # Safe AST math evaluator (no eval)
│   ├── search.py              # Mock async search tool
│   ├── weather.py             # Mock async weather tool
│   ├── todo.py                # Flat atomic todo_* CRUD tools isolated by session_id + cwd
│   └── read_docs.py           # CWD-confined list_docs & read_docs with cursor pagination & budget truncation
├── runtime/
│   ├── loop.py                # Stateless 4-step async generator, max_steps & cooperative cancel checkpoints
│   ├── tool_pipeline.py       # 4-stage tool pipeline (cancel/validate/permission-HITL/exec) & reconcile helper
│   └── tracer.py              # Structured trace collection & traces.jsonl persistence
├── session/
│   ├── store.py               # Append-only session.jsonl persistence & read-only session/todos loader
│   ├── context.py             # WindowContextBuilder & backward-compatible re-exports
│   ├── tokens.py              # CJK/ASCII token estimation & usage calibration
│   ├── facts.py               # DeterministicFacts extraction from ToolMessage metadata, paths & todos
│   ├── reminders.py           # <system-reminder> builders (memories, todos, abnormal turns, fallback)
│   ├── compaction.py          # Atomic turn grouping, 4-section structured compaction & sliding-window fallback
│   └── memory.py              # LightweightMemoryManager (rule extraction & keyword+recency recall)
├── harness.py                 # Stateful orchestrator (AgentHarness, PreparedTurn, context assembly, persistence & overflow recovery)
├── driver.py                  # Top-level streaming entry points (`chat`, `run_chat`, thin cancellable `TurnStream` handle)
└── ui/
    ├── asa.py                 # Unified `asa` launcher routing to tui / cli / config
    ├── config_cli.py          # Interactive CLI setup wizard, model list & masked config summary
    ├── config_tui.py          # Textual ConfigModalScreen & standalone ConfigApp
    ├── models_tui.py          # Textual ModelsModalScreen for switching/adding/editing/deleting profiles
    ├── errors.py              # User-facing error, compaction divider & tool-end formatting helpers
    ├── cli.py                 # Thin async CLI adapter (multi-session commands, `/config`, Ctrl+C cancel)
    ├── tui.py                 # Thin Textual TUI app (native async workers, onboarding/settings, layout)
    └── tui_views.py           # Persisted session reconstruction & inspector/chat rendering helpers
tests/                         # Offline unit & integration tests (zero API key required)
```

## State, Context & Memory Invariants

- **Workspace-Anchored Storage**: `<cwd>/.smallest-agent/sessions/<session_id>/{session.jsonl, memory.md, todos.json, traces.jsonl}`.
- **Events vs. Durable Facts**: `AgentEvent` is ephemeral streaming output; `SessionEntry` (`SessionHeaderEntry`, `MessageEntry`, `CompactionEntry`) is append-only durable history in `session.jsonl`, while human-editable session memories live in `memory.md` (`MemoryItem`).
- **Prefix-Cache-First History**: Freeze `SessionHeaderEntry.system_prompt` on creation (legacy empty headers fall back to `base_system_prompt`); keep persisted `MessageEntry` bytes append-only; truncate large tool outputs at the tool layer (`read_docs`/`list_docs` cursors) plus one-time `ToolResult.to_llm_content(max_chars)`.
- **Protocol Validity & Isolation**: `AssistantMessage.tool_calls` must pair 1:1 with `ToolMessage`s (`validate_protocol_sequence`); mid-turn interruption synthesizes empty `ToolResult(ok=False, output="", error="用户中断", interrupted=True)`; `thought` never enters `AssistantMessage` or prompts (live UI + `traces.jsonl` only).
- **Dynamic State via `<system-reminder>`**: Pre-turn threshold-recalled `MemoryItem` items from `memory.md`, todo deltas/snapshots, prior abnormal boundaries (`interrupted`/`max_steps`/`error`), and sliding-window notices append to `UserMessage.reminders` (persisted in `session.jsonl`, hidden from chat UI rendering of `UserMessage.content`).
- **Compaction & Overflow Recovery**: Post-turn check at `compaction_trigger_ratio` (`0.75`) runs 4-section structured compaction preserving recent `compaction_protected_turns` (`2`), `A -> B` evolution on `revision >= 2`, and `DeterministicFacts`, falling back to atomic-turn `sliding_window` (`0.50`) only on threshold failure. On `ProviderError(code="CONTEXT_LENGTH_EXCEEDED")`, `AgentHarness.execute_turn` runs one forced structured compaction (`2 -> 1 -> 0` protected turns, no sliding-window fallback) and retries; failure emits `CONTEXT_OVERFLOW_COMPACTION_FAILED`.
- **TUI Multi-Session Reconstruction**: Mount, switch, and restart reconstruct chat history, compaction dividers, context usage %, `Summary` + `DeterministicFacts`, isolated `todos.json`, `memory.md` (`MemoryItem`), and `traces.jsonl`.

## Verification

- Offline full suite: `uv run pytest` (uses `FakeAdapter` / mocks; skips `@pytest.mark.live`).
- Opt-in live smoke test: `uv run pytest -m live` (requires `OPENAI_API_KEY` in `.env` or env).
