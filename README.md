# a-smallest-agent

从零实现的最小可用异步流式 Agent Runtime（Python 3.13 + Pydantic v2 + `openai.AsyncOpenAI`），不依赖任何外部 Agent 框架（无 `langgraph` / `openhands` / `openclaw` / `PI` / Assistants API）。

---

## 运行方式

### 1. 环境与安装

- **Python**：3.13+
- **包管理**：[`uv`](https://docs.astral.sh/uv/)

```bash
uv sync
```

### 2. 配置环境变量

复制 [.env.example](.env.example) 为 `.env` 并填入有效凭证（`.env` 与 `.smallest-agent/` 已列入 [.gitignore](.gitignore)，严禁将 API Key 写入源码）：

```bash
cp .env.example .env
```

支持通过 `.env` 或环境变量配置的字段定义于 [`src/smallest_agent/config.py`](src/smallest_agent/config.py)（`AgentConfig`）：

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `OPENAI_API_KEY` | `None` | OpenAI 兼容接口密钥（离线测试无需填写） |
| `OPENAI_BASE_URL` | `None` | 可选自定义兼容端点（如私有代理或兼容服务） |
| `OPENAI_MODEL` | `gpt-4o-mini` | 默认模型名 |
| `MAX_STEPS` | `8` | 单轮最大推理步数（`>= 1`） |
| `REQUEST_TIMEOUT_S` | `60.0` | 单次 LLM 请求与流式读取空闲超时（秒） |
| `TOOL_TIMEOUT_S` | `30.0` | 单个工具执行超时（秒） |
| `MAX_RETRIES` | `2` | 首包前可重试错误的最大重试次数 |
| `MAX_TOOL_OUTPUT_CHARS` | `8000` | 回传 LLM 的工具输出字符上限 |
| `CONTEXT_WINDOW_TOKENS` | `128000` | 模型上下文窗口 Token 上限（`>= 256`） |
| `COMPACTION_TRIGGER_RATIO` | `0.75` | 轮次间触发常规上下文压缩的高水位比例（`0.0 ~ 1.0`） |
| `COMPACTION_LOW_WATERMARK_RATIO` | `0.50` | 常规压缩失败时降级滑动窗口的目标低水位比例（`< COMPACTION_TRIGGER_RATIO`） |
| `COMPACTION_PROTECTED_TURNS` | `2` | 常规压缩时强制保留的最近完整原子轮次数（`>= 1`） |
| `COMPACTION_TIMEOUT_S` | `45.0` | 单次结构化压缩 LLM 调用超时（秒，`> 0`） |

### 3. 启动 CLI / TUI

```bash
# 异步命令行 REPL（CLI）
uv run smallest-agent
# 或 uv run python -m smallest_agent.ui.cli

# 原生异步终端界面（Textual TUI）
uv run smallest-agent-tui
# 或 uv run python -m smallest_agent.ui.tui
```

编程式入口：通过 [`AgentHarness.from_config()`](src/smallest_agent/harness.py) 驱动多会话流式对话（`stream_turn()` / `run_turn()`）。

### 4. 运行测试

```bash
# 离线全量测试（使用 FakeAdapter 与 Mock client，无需 API Key，默认跳过真机冒烟）
uv run pytest

# 可选真机冒烟测试（需在 .env 或环境变量中配置有效 OPENAI_API_KEY）
uv run pytest -m live
```

---

## 系统架构与核心机制

详细设计契约与验证矩阵见：
- [`docs/agent-loop.md`](docs/agent-loop.md) — 核心循环、双层事件流、协作式取消与持久化架构
- [`docs/tools.md`](docs/tools.md) — 工具 Schema 守卫、4 阶段执行 Pipeline 与 9 个内置原子工具
- [`docs/context-and-session.md`](docs/context-and-session.md) — Prefix-Cache-First 上下文管理、增量压缩、超窗恢复与 TUI 状态重建
- [`docs/ai-log.md`](docs/ai-log.md) — 开发演进、架构取舍与问题排查记录

### 1. 五层严格单向无环架构

下层模块严禁反向导入上层模块，子包最多保留 1 层目录深度：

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

| 层级 | 模块组成 | 核心职责 |
|---|---|---|
| **契约层** | [`config.py`](src/smallest_agent/config.py)、[`types.py`](src/smallest_agent/types.py) | 运行时/压缩配置、共享不可变 Pydantic v2 模型、事件、`SessionEntry`、`DeterministicFacts` 与 `validate_protocol_sequence` |
| **传输层** | [`llm/`](src/smallest_agent/llm/base.py)（`base.py`, `think_parser.py`, `openai_adapter.py`, `fake_adapter.py`） | `ProviderAdapter` 窄口、`<think>...</think>` 跨分片状态机、首包前退避重试、流中不重试、上下文超限信号归一化 |
| **工具层** | [`tools/`](src/smallest_agent/tools/registry.py)（`base.py`, `registry.py`, `calculator.py`, `search.py`, `weather.py`, `todo.py`, `read_docs.py`） | 注册期静态扁平 Schema 守卫、9 个扁平原子异步工具、`read_docs`/`list_docs` 游标分页与预算截断 |
| **运行时/会话层** | [`runtime/`](src/smallest_agent/runtime/loop.py)（`loop.py`, `tool_pipeline.py`, `tracer.py`）<br>[`session/`](src/smallest_agent/session/context.py)（`store.py`, `context.py`, `tokens.py`, `facts.py`, `reminders.py`, `compaction.py`, `memory.py`） | 无状态 4 步异步生成器、4 阶段工具 Pipeline、3 检查点协作式取消、`traces.jsonl`；append-only `session.jsonl`、Token 估算标定、确定性事实、`<system-reminder>`、增量压缩与记忆召回 |
| **编排层** | [`harness.py`](src/smallest_agent/harness.py)、[`turn_stream.py`](src/smallest_agent/turn_stream.py) | 唯一有状态编排入口：按 `session_id` 加锁、上下文组装、驱动 `run_loop()`、轮次间 75% 压缩、`CONTEXT_LENGTH_EXCEEDED` 强制恢复与异常收敛 |
| **界面层** | [`ui/`](src/smallest_agent/ui/tui.py)（`errors.py`, `cli.py`, `tui.py`, `tui_views.py`） | 仅通过 `AgentHarness` 与 `types.py` 交互：可读中文错误/工具输出格式化、薄 async CLI 与原生 async Textual TUI 多会话重建 |

### 2. 核心设计要点概览

- **无状态 Loop + 有状态 TurnStream**：[`run_loop()`](src/smallest_agent/runtime/loop.py) 不持有会话状态也不做磁盘 I/O；[`TurnStream`](src/smallest_agent/turn_stream.py) 持有 per-session `asyncio.Lock`，将每步闭合结果按 `validate_protocol_sequence()` 校验后批量落盘。
- **双层事件流与 `thought` 隔离**：`ProviderAdapter` 产出 4 种 `AssistantEvent`，`run_loop()` 与 `TurnStream` 产出成对闭合的 `AgentEvent`（含 `ContextCompactedEvent`）；[`AssistantMessage`](src/smallest_agent/types.py) 显式排除 `thought`，思考过程仅实时展示并写入 `traces.jsonl`。
- **4 阶段工具 Pipeline 与游标截断**：[`tool_pipeline.py`](src/smallest_agent/runtime/tool_pipeline.py) 执行「调度前取消 → 注册表/参数校验 → 权限/HITL → 超时执行」，并在中断时由 `reconcile_interrupted_tool_calls()` 补齐 1:1 `ToolMessage`；[`read_docs.py`](src/smallest_agent/tools/read_docs.py) 通过 `max_chars=6000` 与 `cursor` 分页控制返回体，配合 `ToolResult.to_llm_content(max_chars=...)` 一次性兜底。
- **Prefix-Cache-First 与增量压缩**：会话创建时冻结 `SessionHeaderEntry.system_prompt`，历史 `MessageEntry` 入窗保持 append-only；每轮闭环后在 75% 水位触发复用热前缀的 4 节增量结构化压缩（保留最近 2 轮、`revision >= 2` 显式保留 `A -> B` 演进，附带 `DeterministicFacts`），失败降级 50% `sliding_window`；模型返回 `CONTEXT_LENGTH_EXCEEDED` 时执行 1 次禁止滑动窗口的强制结构化压缩恢复。
- **工作区持久化与 TUI 重建**：状态按 `session_id` 隔离保存在 `<cwd>/.smallest-agent/sessions/<session_id>/{session.jsonl, todos.json, traces.jsonl}`；[`ui/tui_views.py`](src/smallest_agent/ui/tui_views.py) 在新建、切换与重启时重建聊天历史、压缩分割线、水位、摘要、待办、记忆与历史 Trace。

---

## Memory 的召回时机与放置方式

对应 [`src/smallest_agent/turn_stream.py`](src/smallest_agent/turn_stream.py)、[`src/smallest_agent/session/memory.py`](src/smallest_agent/session/memory.py)、[`src/smallest_agent/session/reminders.py`](src/smallest_agent/session/reminders.py) 与 [`src/smallest_agent/session/context.py`](src/smallest_agent/session/context.py) 的实现（详见 [`docs/context-and-session.md`](docs/context-and-session.md) 第 6 节）：

### 1. 召回与写入时机

- **每轮执行前召回（`TurnStream` 组装上下文前）**：
  1. 在取得当前 `session_id` 的会话锁并确保会话存在（冻结 `SessionHeaderEntry.system_prompt`）后，调用 `LightweightMemoryManager.recall(session_id, user_input, store=self._store)`。
  2. 从 `session.jsonl` 读取该会话历史中的 `MemoryEntry`，按规范化文本去重后，结合 `user_input` 与记忆内容的关键词重合度（ASCII 词元与中文双字/单字切分）及时间戳时效性降序打分，返回前 `top_k`（默认 5）条记忆。
  3. 将召回结果填入随后发出的 `TurnStartEvent.recalled_memories`，供 UI 与 `traces.jsonl` 观测。
- **每轮结束后提取写入（`TurnEndEvent` 收尾前）**：
  - 当 `TurnResult.status` 为非 `error` / 非 `interrupted` 时，调用 `LightweightMemoryManager.record_turn()` 从含记忆线索词（如「记住」「偏好」「以后」「我是」 / `remember`, `prefer`, `my name is` 等）的用户输入，以及成功的 `todo_add`、`read_docs` 工具 `metadata` 锚点中提取新记忆，经去重和截断（默认 280 字符）后作为 `MemoryEntry` 追加写入 `session.jsonl`。

### 2. 放置方式：`UserMessage.reminders` append-only `<system-reminder>`

- **为什么不放在顶层 `system_prompt`**：若每轮将动态召回的记忆或摘要拼入顶层 `system_prompt`，只要记忆或摘要变化就会改写请求最前端字节，击穿推理服务端的 **KV Prefix Cache**。
- **现行 Prefix-Cache-First 放置方式**：
  1. 顶层 `system_prompt` 在创建 Session 时冻结写入 `SessionHeaderEntry.system_prompt`，全会话保持不可变。
  2. 本轮召回的 `MemoryEntry`（格式化为 `- [Memory] [<source> | <timestamp>] <content>`）连同 Todo 变更/快照、上一轮异常结束边界（`interrupted` / `max_steps` / `error` / `incomplete`）以及滑动窗口降级提醒，由 `build_turn_reminders()` 组装为 append-only `<system-reminder>`，写入**当轮最新 `UserMessage.reminders`** 并随 `MessageEntry` 持久化到 `session.jsonl`。
- **核心收益**：
  - **前缀缓存命中**：历史轮次的 `UserMessage.reminders` 一经落盘即永不改写，重放时 `UserMessage.to_llm_content()` 产生 100% 确定性的字节序列，新增提醒仅出现在最新一轮末尾。
  - **抗压缩语义**：原始 `MemoryEntry` 独立持久化在 `session.jsonl`（不因历史消息压缩而丢失），每轮均按需重新召回并注入当轮最新 `UserMessage.reminders`。
  - **UI 双视图隔离**：`UserMessage.to_llm_content()` 仅在线协议发送给 LLM 时拼装 `<compaction_summary>` 与 `<system-reminder>`；TUI 聊天主区与 CLI `/history` 仅渲染纯净 `UserMessage.content`。
