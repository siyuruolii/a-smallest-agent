# a-smallest-agent

基于 Python 3.13、Pydantic v2、`openai.AsyncOpenAI` 与 Textual 从零实现的异步流式 Agent Runtime。核心循环、工具体系、多会话上下文压缩与持久化均自主实现，不依赖任何外部 Agent 框架（无 `langgraph` / `openhands` / `openclaw` / `PI` / Assistants API），且不在代码中硬编码 LLM API Key。

---

## 运行方式

### 1. 环境与启动

- **前置要求**：Python `>= 3.13`、[`uv`](https://docs.astral.sh/uv/)

```bash
# 安装依赖
uv sync

# 可选：全局安装 `asa` 命令，之后可在任意目录直接运行
uv tool install -e .

# 离线体验（内置脚本化 Demo Adapter，无需 API Key）
uv run asa --demo
uv run asa cli --demo

# 实机启动（默认 Textual TUI；首次无有效 Key 时自动弹出初始化配置界面）
uv run asa
```

常用子命令与交互入口（[`src/smallest_agent/ui/asa.py`](src/smallest_agent/ui/asa.py)）：

- **TUI**：`uv run asa` / `uv run asa tui`（支持 `--cwd`、`--session`、`--profile`、`--demo`；快捷键 `Ctrl+N` 新建会话、`F2` 切换模型、`Ctrl+,` 打开设置、`Ctrl+X` 中断当前轮次、`Ctrl+Q` 退出）。
- **CLI**：`uv run asa cli`（支持 `--cwd`、`--session`、`--title`、`--profile`、`--demo`；内置 `/new`、`/sessions`、`/switch`、`/history`、`/status`、`/model`、`/config`、`/help`、`/exit`，支持 `Ctrl+C` 协作取消）。
- **配置与模型档**：`uv run asa config`（`--cli` 终端向导、`--show` 查看脱敏配置来源）、`uv run asa models`（`list` / `add` / `use <name>` / `remove <name>`）。
- **兼容别名与编程入口**：`uv run smallest-agent` / `uv run smallest-agent-tui`，以及 [`driver.chat()`](src/smallest_agent/driver.py) / [`AgentHarness.from_config()`](src/smallest_agent/harness.py)。

### 2. 配置与测试

- **配置优先级**：`--profile > 环境变量 > <cwd>/.env > ~/.smallest-agent/config.env / models.json > 代码默认值`。可复制 [`.env.example`](.env.example) 为 `.env`，或通过 `asa config` / `asa models` 持久化（`.env` 与 `.smallest-agent/` 已列入 [`.gitignore`](.gitignore)）；全部字段与默认值见 [`src/smallest_agent/config.py`](src/smallest_agent/config.py)。

```bash
# 离线全量测试（使用 FakeAdapter 与 Mock client，无需 API Key，默认跳过 @pytest.mark.live）
uv run pytest

# 可选：真机冒烟测试（需配置有效 OPENAI_API_KEY）
uv run pytest -m live
```

---

## 系统设计

### 一次 Turn 的端到端流转

```text
用户输入 (ui/ TUI · CLI)
  │
  ▼
driver.py::chat() / TurnStream  (统一流式运行入口 · 暴露 async for / cancel() / result)
  │
  ▼
harness.py::AgentHarness  (持会话锁串行调度 · 有状态总控)
  │
  ├─ 1. 装配上下文 (prepare_turn_context → session/)
  │     ├─ memory.py  ：从 memory.md 阈值召回记忆
  │     └─ context.py ：读 session.jsonl / todos.json，拼装 <system-reminder> 与 AgentContext
  │
  ├─ 2. 驱动无状态循环 (execute_turn → runtime/loop.py::run_loop，受 MAX_STEPS 与 CancelToken 约束)
  │     ├─ llm/ (OpenAIAdapter + ThinkStreamParser) ──▶ 流式产出 AssistantEvent
  │     ├─ 若有 tool_calls：tool_pipeline.py ──▶ tools/ (9 个原子工具) ──▶ ToolResult 回到下一轮推理
  │     └─ 全程向外流式产出 AgentEvent
  │
  └─ 3. 消费 AgentEvent 并收口
        ├─ 实时渲染 ──▶ ui/ 展示思考、正文、工具状态与上下文水位
        ├─ 记录追踪 ──▶ runtime/tracer.py 将非 delta 事件写入 traces.jsonl
        └─ 持久化   ──▶ session/store.py 按闭合步写入 session.jsonl；
                        轮末提取记忆至 memory.md，达水位或超窗时经 compaction.py 压缩
```

**分层边界（严格六层单向依赖，下层绝不反向导入上层）**：
`config.py / types.py` ← `llm/` & `tools/` ← `runtime/` & `session/` ← `harness.py` ← `driver.py` ← `ui/`

- **核心 Loop 与流式解析**：[`run_loop()`](src/smallest_agent/runtime/loop.py) 无状态执行 4 步循环（含 `MAX_STEPS=8` 与 `CancelToken` 3 检查点），[`ThinkStreamParser`](src/smallest_agent/llm/think_parser.py) 实时分离思考、正文与 `tool_calls`。详述见 [`docs/agent-loop.md`](docs/agent-loop.md)。
- **工具体系**：[`ToolRegistry`](src/smallest_agent/tools/registry.py) 实施扁平 Schema 静态守卫与五段式 Prompt 规范，异常收敛为自愈 `ToolResult`；内置 `calculator`、`weather`、`search`、`list_docs`、`read_docs`、`todo_*` 共 9 个原子工具。详述见 [`docs/tools.md`](docs/tools.md)。
- **多会话隔离与上下文压缩**：按 `<cwd>/.smallest-agent/sessions/<session_id>/` 隔离存储 `{session.jsonl, memory.md, todos.json, traces.jsonl}`；遵循 Prefix-Cache-First（冻结 `system_prompt`、`thought` 不入历史），支持 `0.75` 水位 4 节增量压缩、`0.50` 滑动窗口降级、超窗强制压缩恢复与 TUI 重启完整重建。详述见 [`docs/context-and-session.md`](docs/context-and-session.md)。
- **异常处理与可观测性**：[`OpenAIAdapter`](src/smallest_agent/llm/openai_adapter.py) 仅首包前退避重试，流中不重放；损坏历史行与非关键钩子异常不阻断主对话；[`Tracer`](src/smallest_agent/runtime/tracer.py) 持久化执行追踪，[`ui/errors.py`](src/smallest_agent/ui/errors.py) 统一输出可读中文错误。

### 核心数据结构

所有共享契约基于不可变 Pydantic v2 模型定义在 [`src/smallest_agent/types.py`](src/smallest_agent/types.py)，严格区分瞬时流式事件与持久化事实：

| 类别 | 核心类型 | 职责与载体边界 | 详细契约 |
|---|---|---|---|
| **消息与工具** | `Message`（`UserMessage` / `AssistantMessage` / `ToolMessage`）、`ToolDefinition`、`ToolCall`、`ToolResult` | 会话消息与工具调用/自愈结果契约；`AssistantMessage` 显式不含 `thought` | [`docs/agent-loop.md`](docs/agent-loop.md) 第 3 节、[`docs/tools.md`](docs/tools.md) 第 2 节 |
| **双层流式事件** | 传输层 `AssistantEvent`（`ThinkingDelta` / `TextDelta` / `ToolCallDelta` / `AssistantDone`）；运行时 `AgentEvent`（成对 `Turn` / `Step` / `Assistant` / `Tool` / `ToolApproval` + `ContextCompactedEvent`） | 仅在内存中流转，驱动实时 UI 输出与执行追踪 | [`docs/agent-loop.md`](docs/agent-loop.md) 第 4 节 |
| **持久化事实** | `SessionEntry`（`SessionHeaderEntry` / `MessageEntry` / `CompactionEntry` 含 `DeterministicFacts`） | append-only 写入 `session.jsonl`，冻结 `system_prompt` 并支撑重启重建 | [`docs/context-and-session.md`](docs/context-and-session.md) 第 2 节 |
| **记忆与追踪** | `MemoryItem`、`TraceRecord` | `MemoryItem` 独立存于 `memory.md`；`TraceRecord` 封装非 delta `AgentEvent` 写入 `traces.jsonl` | [`docs/context-and-session.md`](docs/context-and-session.md) 第 6 节、[`docs/agent-loop.md`](docs/agent-loop.md) 第 6 节 |
| **运行上下文** | `AgentContext`、`ContextSnapshot`、`TurnResult`、`CancelToken`、`SessionStateSummary` | 承载无状态循环输入、窗口装配快照、轮次收口、协作取消与会话聚合状态 | [`src/smallest_agent/types.py`](src/smallest_agent/types.py) |

---

## Memory 的召回时机与放置方式

- **存储与写入时机**：会话记忆独立保存在 `<cwd>/.smallest-agent/sessions/<session_id>/memory.md`（支持人类直接编辑，不混入 `session.jsonl`）；每轮正常收尾前，由 [`LightweightMemoryManager`](src/smallest_agent/session/memory.py) 从含记忆线索词的用户输入中去重提取并原子追加。
- **召回时机**：每轮执行前、组装上下文前触发召回，对 `memory.md` 条目做去噪分词与关键词重合系数评分，仅返回达到阈值（默认 `MEMORY_RECALL_MIN_SCORE=0.25`、Top `5`）的结果，未达阈值不注入任何无关记忆。
- **放置方式与原因**：召回非空时统一组装为 append-only `<system-reminder>`，写入**当轮最新 `UserMessage.reminders`** 并随 `MessageEntry` 落盘（聊天 UI 主区仅渲染纯净 `UserMessage.content`）。相比改写顶层 `system_prompt`，该方式既能保住服务端 KV Prefix Cache 不被击穿，又因记忆源独立存于 `memory.md` 而天然抗历史压缩。

> 详细存储格式、提取线索词、阈值评分算法与 `<system-reminder>` 持久化边界见 [`docs/context-and-session.md`](docs/context-and-session.md) 第 6 节。

---

## 文档索引

| 文档 | 说明 |
|---|---|
| [`docs/agent-loop.md`](docs/agent-loop.md) | 架构分层、4 步异步循环、双层事件流、协作式取消与 `session.jsonl` 持久化 |
| [`docs/tools.md`](docs/tools.md) | 静态扁平 Schema 守卫、4 阶段工具执行 Pipeline 与 9 个内置原子工具 |
| [`docs/context-and-session.md`](docs/context-and-session.md) | Prefix-Cache-First 上下文管理、增量压缩、超窗恢复、`memory.md` 与 TUI 状态重建 |
| [`docs/ai-log.md`](docs/ai-log.md) | AI Prompt、开发演进阶段、架构取舍与问题排查记录 |
