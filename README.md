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
- **兼容别名与编程入口**：`uv run smallest-agent` / `uv run smallest-agent-tui`，以及 [`AgentHarness.from_config()`](src/smallest_agent/harness.py)。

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

项目采用**五层严格单向无环架构**（子包最多 1 层深度，下层绝不反向导入上层）：

```text
config.py / types.py
        ▲
   ┌────┴────┐
  llm/     tools/
   └────┬────┘
        ▲
 ┌──────┴──────┐
runtime/    session/
 └──────┬──────┘
        ▲
harness.py / turn_stream.py
        ▲
       ui/
```

- **核心 4 步 Loop 与流式解析**：[`run_loop()`](src/smallest_agent/runtime/loop.py) 作为无状态异步生成器执行「接收输入 → 流式推理与解析（[`ThinkStreamParser`](src/smallest_agent/llm/think_parser.py) 分离 `<think>`/`reasoning_content`、正文与 `tool_calls`）→ 4 阶段工具执行 Pipeline → 校验闭合或收敛」，受 `MAX_STEPS`（默认 `8`）与 `CancelToken` 3 检查点协作取消约束。详细契约见 [`docs/agent-loop.md`](docs/agent-loop.md)。
- **工具注册与内置原子工具**：[`ToolRegistry`](src/smallest_agent/tools/registry.py) 在注册期强制执行静态扁平 Schema 守卫与五段式 `ToolPromptSpec` 规范，参数与执行异常均收敛为带 `error_code` 与 `hint` 的自愈 `ToolResult`。内置 9 个原子工具：`calculator`、`weather`、`search`、`list_docs`、`read_docs`、`todo_add`、`todo_list`、`todo_complete`、`todo_delete`。详细设计见 [`docs/tools.md`](docs/tools.md)。
- **多 Session 隔离与状态重建**：所有会话状态按工作区与 `session_id` 隔离保存在 `<cwd>/.smallest-agent/sessions/<session_id>/{session.jsonl, memory.md, todos.json, traces.jsonl}`，由 [`TurnStream`](src/smallest_agent/turn_stream.py) 持会话锁串行驱动，并在 TUI 新建、切换或重启时完整重建历史、水位、待办与追踪。详细设计见 [`docs/context-and-session.md`](docs/context-and-session.md) 第 7 节。
- **Context 管理与压缩策略**：遵循 Prefix-Cache-First 原则——创建会话时冻结 `SessionHeaderEntry.system_prompt`；用户输入与 `1:1` 配对的工具结果按 append-only 入窗；`thought` 显式不进入 `AssistantMessage` 与后续上下文（仅实时展示并写入 `traces.jsonl`）。每轮结束后达到 `0.75` 水位触发复用热前缀的 4 节增量结构化压缩（附带程序提取的 `DeterministicFacts`，失败则按原子轮次降级至 `0.50` 滑动窗口）；遇到模型返回 `CONTEXT_LENGTH_EXCEEDED` 时执行 1 次禁止滑动窗口的强制结构化压缩恢复。详细设计见 [`docs/context-and-session.md`](docs/context-and-session.md) 第 1–5 节。
- **异常处理与执行 Trace**：[`OpenAIAdapter`](src/smallest_agent/llm/openai_adapter.py) 仅首包前退避重试，流中不重放；坏 JSONL 行与非关键钩子异常不阻断主对话；[`Tracer`](src/smallest_agent/runtime/tracer.py) 将非 delta 事件落盘至 `traces.jsonl`，[`ui/errors.py`](src/smallest_agent/ui/errors.py) 统一格式化中文可读错误。详细边界见 [`docs/agent-loop.md`](docs/agent-loop.md) 与 [`docs/context-and-session.md`](docs/context-and-session.md)。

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
