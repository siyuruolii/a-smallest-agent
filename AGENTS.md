# AGENTS.md

Architectural invariants, tech stack, and module boundaries for `a-smallest-agent`.

## Tech Stack

- **Runtime & Packaging**: Python 3.13 managed via `uv` (`pyproject.toml`), `pytest`, and `python-dotenv`.
- **Schemas & Data Contracts**: `pydantic` v2 for tool argument schemas (`model_json_schema()` / `model_validate()`), config, session, memory, and trace models.
- **LLM Transport**: `openai` SDK (`openai.AsyncOpenAI` streaming `chat.completions`) strictly as a thin transport adapter behind `llm/base.py::ProviderAdapter` (narrow waist emitting `AssistantEvent`s).
- **Execution Model**: Async streaming core Agent Runtime (`runtime/loop.py` is a stateless async generator yielding symmetric `AgentEvent`s with cooperative cancellation checkpoints); `harness.py` assembles runtime context and handles persistence/tracing as the single entry point for plain CLI and Phase 4 `textual` TUI (native async workers, no thread bridging).
- **Guardrails**:
  - Build the core Agent Runtime from scratch (zero agent framework dependencies such as `langgraph`, `openhands`, `openclaw`, `PI`, or Assistants/Agents APIs).
  - Load LLM credentials exclusively from `.env` or environment variables; keep `.env` and `.smallest-agent/` gitignored.

## Repository Boundaries & Dependency Order

Keep every file single-purpose; avoid merging loop, parser, tools, storage, and UI into a monolithic `agent.py`. See `docs/design/agent-loop.md` and `docs/design/tools.md` for the detailed loop, event, tool pipeline, schema, and session-entry contracts.

Enforce strict one-way layering (lower layers never import higher layers):

`config.py` / `types.py` ← `llm/` & `tools/` ← `runtime/` & `session/` ← `harness.py` ← `ui/`

```text
src/smallest_agent/
├── config.py              # Pydantic runtime & env configuration
├── types.py               # Shared Pydantic data contracts, events, SessionEntry & domain errors
├── llm/
│   ├── base.py            # ProviderAdapter protocol & normalized AssistantEvent types
│   ├── think_parser.py    # Streaming <think>...</think> state machine (plus reasoning_content)
│   ├── openai_adapter.py  # Thin AsyncOpenAI streaming transport with pre-stream retry & tool-call assembly
│   └── fake_adapter.py    # Deterministic scripted ProviderAdapter for offline tests
├── tools/
│   ├── base.py            # ToolDefinition, ToolPromptSpec, AgentTool, ToolContext(session_id, cwd), ToolExecutionOutput/Error
│   ├── registry.py        # Registration, static flat-schema guard, ToolDefinition export & validation primitives
│   ├── calculator.py      # Safe AST expression evaluator (no eval)
│   ├── search.py          # Mock async search tool
│   ├── weather.py         # Mock async weather tool
│   ├── todo.py            # Flat atomic todo_* CRUD tools isolated by session_id + cwd
│   └── read_docs.py       # CWD-confined list_docs & read_docs with path-traversal guard
├── runtime/
│   ├── loop.py            # Stateless 4-step async generator, multi-stage tool pipeline (validation/permission/HITL/exec), max_steps & cancel
│   └── tracer.py          # Structured trace collection & traces.jsonl persistence
├── session/
│   ├── store.py           # Append-only multi-session disk persistence (session.jsonl)
│   ├── context.py         # Context reconstruction from SessionEntry, pruning & compaction
│   └── memory.py          # Lightweight memory extraction, recall & fixed-slot injection
├── harness.py             # Stateful orchestrator: context assembly, TurnStream, trace & session persistence
└── ui/
    ├── cli.py             # Thin async CLI adapter (multi-session commands, Ctrl+C cancel)
    └── tui.py             # Thin Textual TUI adapter (native async workers, session switcher, chat, inspector)
tests/                     # Offline unit & integration tests (zero API key required)
```

## State, Context & Memory Invariants

- **Workspace-Anchored Storage**: Persist runtime state under `cwd`, isolated by `session_id`:
  `<cwd>/.smallest-agent/sessions/<session_id>/{session.jsonl, todos.json, traces.jsonl}`.
- **Events vs. Durable Facts**:
  - `AgentEvent` is an ephemeral streaming runtime event (`Start` ↔ `End` lifecycle pairs plus stream deltas) consumed by UI, `Tracer`, and `harness.py`.
  - `SessionEntry` (`SessionHeaderEntry`, `MessageEntry`, `CompactionEntry`, `MemoryEntry`) is the append-only durable fact persisted in `session.jsonl`, used both to reconstruct the context window on restart and to render type-filtered UI history (e.g., `user` / `assistant` messages only).
- **Protocol Validity & Cooperative Cancellation**:
  - Keep `system_prompt` separate from `messages` so `System Prompt` → fixed `Memory` slot → optional `Summary` remains intact across compaction.
  - Every `AssistantMessage.tool_calls` entry must pair 1-to-1 with `ToolMessage`s; on mid-turn cooperative user interruption inside `loop.py` safe checkpoints, synthesize empty `ToolResult(output="", ok=False, error="用户中断", interrupted=True)` for unfinished/pending tool calls.
- **Context Composition**:
  - Include `user` inputs, full current-turn `tool_call`/`tool_result`, recent pruned `tool_result` (preserving IDs/anchors for follow-up tool calls while truncating verbose bodies), and `assistant` final answers.
  - Keep `thought` out of `AssistantMessage` and long-term conversation context; record it only in live UI events and `traces.jsonl`.
- **Memory Recall & Placement**:
  - Recall lightweight memory entries prior to assembling each turn's prompt and inject them into a fixed `Memory` section immediately following `System Prompt` (with source and timestamp), matching `README.md`.

## Phases & Verification

1. **Phase 1 — Core Loop, Adapter & Tools**: `config`/`types`, `ToolDefinition`/`AgentTool`/`ToolRegistry` (with static flat-schema guard) + 9 flat atomic async tools, `ProviderAdapter` + `ThinkStreamParser` + `FakeAdapter`, stateless async generator `loop.py` (with 4-stage tool pipeline, symmetric `AgentEvent`s & cooperative cancellation), offline unit tests.
2. **Phase 2 — Harness, Persistent `SessionEntry` & Memory**: `harness.py` orchestrator (`TurnStream`), append-only `session.jsonl` (`SessionEntry`), context window reconstruction & compaction, lightweight memory recall/injection, and persistence tests.
3. **Phase 3 — Robustness, Live Smoke & Docs**: Pre-stream retry/timeout, mid-stream/tool/max-step recovery, `traces.jsonl` logging, `.env.example` + opt-in live smoke test, `README.md` (run guide, architecture, memory recall timing & placement), and `docs/ai-log.md`.
4. **Phase 4 — TUI & CLI**: `textual` multi-pane UI with native async workers (sessions, chat, trace/tool/memory inspector) + thin async CLI fallback.

Run `uv run pytest` offline with deterministic Fake/Mock LLM coverage; keep live LLM verification opt-in.
