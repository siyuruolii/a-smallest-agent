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

Keep every file single-purpose; avoid merging loop, parser, tools, storage, and UI into a monolithic `agent.py`. See `docs/design/agent-loop.md`, `docs/design/tools.md`, and `docs/design/context-and-session.md` for the detailed loop, event, tool pipeline, schema, context compaction, and session-entry contracts.

Enforce strict one-way layering (lower layers never import higher layers):

`config.py` / `types.py` ← `llm/` & `tools/` ← `runtime/` & `session/` ← `harness.py` ← `ui/`

- `session/` must never import `tools/`, `llm/`, `runtime/`, `harness.py`, or `ui/`.
- `ui/` must never import `session/`, `runtime/`, `tools/`, or `llm/` directly; read persisted state and run turns through `harness.py` and shared `types.py` contracts.

```text
src/smallest_agent/
├── config.py              # Pydantic runtime, context-window & compaction configuration
├── types.py               # Shared Pydantic data contracts, events, SessionEntry, DeterministicFacts & domain errors
├── llm/
│   ├── base.py            # ProviderAdapter protocol & normalized AssistantEvent types
│   ├── think_parser.py    # Streaming <think>...</think> state machine (plus reasoning_content)
│   ├── openai_adapter.py  # Thin AsyncOpenAI streaming transport with pre-stream retry, overflow detection & tool-call assembly
│   └── fake_adapter.py    # Deterministic scripted ProviderAdapter for offline tests
├── tools/
│   ├── base.py            # ToolDefinition, ToolPromptSpec, AgentTool, ToolContext(session_id, cwd), ToolExecutionOutput/Error
│   ├── registry.py        # Registration, static flat-schema guard, ToolDefinition export & validation primitives
│   ├── calculator.py      # Safe AST expression evaluator (no eval)
│   ├── search.py          # Mock async search tool
│   ├── weather.py         # Mock async weather tool
│   ├── todo.py            # Flat atomic todo_* CRUD tools isolated by session_id + cwd
│   └── read_docs.py       # CWD-confined list_docs & read_docs with path-traversal guard, budget truncation & cursor pagination
├── runtime/
│   ├── loop.py            # Stateless 4-step async generator, multi-stage tool pipeline (validation/permission/HITL/exec), max_steps & cancel
│   └── tracer.py          # Structured trace collection & traces.jsonl persistence
├── session/
│   ├── store.py           # Append-only multi-session persistence (session.jsonl) & read-only todos/session state helpers
│   ├── context.py         # Prefix-cache-first window reconstruction, between-turn/overflow compaction & DeterministicFacts
│   └── memory.py          # Lightweight memory extraction & keyword+recency recall
├── harness.py             # Stateful orchestrator: context assembly, TurnStream, overflow recovery, trace & session persistence
└── ui/
    ├── errors.py          # Human-readable UI error & compaction event formatting helpers
    ├── cli.py             # Thin async CLI adapter (multi-session commands, Ctrl+C cancel)
    └── tui.py             # Thin Textual TUI adapter (native async workers, multi-session reconstruction, chat, inspector)
tests/                     # Offline unit & integration tests (zero API key required)
```

## State, Context & Memory Invariants

- **Workspace-Anchored Storage**: Persist runtime state under `cwd`, isolated by `session_id`:
  `<cwd>/.smallest-agent/sessions/<session_id>/{session.jsonl, todos.json, traces.jsonl}`.
- **Events vs. Durable Facts**:
  - `AgentEvent` is an ephemeral streaming runtime event (`Start` ↔ `End` lifecycle pairs, stream deltas, and `ContextCompactedEvent`) consumed by UI, `Tracer`, and `harness.py`.
  - `SessionEntry` (`SessionHeaderEntry`, `MessageEntry`, `CompactionEntry`, `MemoryEntry`) is the append-only durable fact persisted in `session.jsonl`, used both to reconstruct the context window on restart and to render type-filtered UI history (`user` / `assistant` messages and optional compaction dividers).
- **Prefix-Cache-First History & Tool Truncation**:
  - **Frozen System Prompt**: Freeze the session's `system_prompt` snapshot in `SessionHeaderEntry.system_prompt` on creation; never rewrite top-level `system_prompt` per turn with dynamic memories or summaries (legacy headers with empty `system_prompt` fall back to current `base_system_prompt`).
  - **Strict Append-Only History**: Never mutate older `ToolMessage` bodies post-hoc across turns. Truncate large tool outputs at the tool layer (`read_docs` / `list_docs` budget truncation with continuation `cursor`s) plus a deterministic one-time wire cap (`ToolResult.to_llm_content(max_chars)`).
- **Protocol Validity & Cooperative Cancellation**:
  - Every `AssistantMessage.tool_calls` entry must pair 1-to-1 with `ToolMessage`s; on mid-turn cooperative user interruption inside `loop.py` safe checkpoints, synthesize empty `ToolResult(output="", ok=False, error="用户中断", interrupted=True)` for unfinished/pending tool calls.
  - Keep `thought` out of `AssistantMessage` and long-term conversation context; record it only in live UI events and `traces.jsonl`.
- **Memory & Dynamic State via `<system-reminder>`**:
  - Recall lightweight `MemoryEntry` items before each turn and inject them—along with todo snapshots/changes, previous-turn abnormal boundary notices (`interrupted` / `max_steps` / `error` / `incomplete`), and sliding-window degradation notices—as append-only `<system-reminder>` blocks on the latest `UserMessage.reminders` (persisted in `session.jsonl` for deterministic replay, hidden from chat UI rendering of `UserMessage.content`).
- **Between-Turn & Overflow Compaction**:
  - **Between-Turn 75% Incremental Compaction**: Checked after each completed turn closes against `compaction_trigger_ratio` (default `0.75` of `context_window_tokens`). Reuses the hot prefix to run 4-section structured compaction while protecting recent turns (`compaction_protected_turns`, default `2`), preserving `A -> B` decision evolution on `revision >= 2` (`ADD` / `MODIFY` / `DELETE`), and appending program-extracted `DeterministicFacts`. Falls back to atomic-turn `sliding_window` down to `compaction_low_watermark_ratio` (`0.50`) only on threshold compaction failure.
  - **Overflow Forced Compaction**: On `ProviderError(code="CONTEXT_LENGTH_EXCEEDED")`, `TurnStream` performs one forced structured compaction (`trigger="context_overflow"`, shrinking protected turns `2 -> 1 -> 0` if needed, sliding-window fallback forbidden) and retries; if compaction or retry fails, emits `CONTEXT_OVERFLOW_COMPACTION_FAILED` and formats human-readable errors via `ui/errors.py`.
- **TUI Multi-Session Reconstruction**:
  - Reconstruct each session's chat history, compaction dividers, context usage, active structured summary + `DeterministicFacts`, isolated `todos.json`, `MemoryEntry` items, and historical `traces.jsonl` events (`[thought]`, `[tool:*]`, `[context_compacted]`, `[error]`) on mount, session switch, and restart.

## Phases & Verification

1. **Phase 1 — Core Loop, Adapter & Tools**: `config`/`types`, `ToolDefinition`/`AgentTool`/`ToolRegistry` (with static flat-schema guard) + 9 flat atomic async tools, `ProviderAdapter` + `ThinkStreamParser` + `FakeAdapter`, stateless async generator `loop.py` (with 4-stage tool pipeline, symmetric `AgentEvent`s & cooperative cancellation), offline unit tests.
2. **Phase 2 — Harness, Persistent `SessionEntry` & Memory**: `harness.py` orchestrator (`TurnStream`), append-only `session.jsonl` (`SessionEntry`), context window reconstruction & compaction, lightweight memory recall/injection, and persistence tests.
3. **Phase 3 — Robustness, Live Smoke & Docs**: Pre-stream retry/timeout, mid-stream/tool/max-step recovery, `traces.jsonl` logging, `.env.example` + opt-in live smoke test, `README.md` (run guide, architecture, memory recall timing & placement), and `docs/ai-log.md`.
4. **Phase 4 — TUI & CLI**: `textual` multi-pane UI with native async workers (sessions, chat, trace/tool/memory inspector) + thin async CLI fallback.

Run `uv run pytest` offline with deterministic Fake/Mock LLM coverage; keep live LLM verification opt-in.
