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
| `COMPACTION_LOW_WATERMARK_RATIO` | `0.50` | 常规压缩失败时降级滑动窗口的目标低水位比例（严格小于 `COMPACTION_TRIGGER_RATIO`） |
| `COMPACTION_PROTECTED_TURNS` | `2` | 常规压缩时强制保留的最近完整原子轮次数（`>= 1`） |
| `COMPACTION_TIMEOUT_S` | `45.0` | 单次结构化压缩 LLM 调用超时（秒，`> 0`） |

### 3. 启动 CLI / TUI

- **异步命令行 REPL（CLI）**：

```bash
uv run smallest-agent
# 或
uv run python -m smallest_agent.ui.cli
```

- **原生异步终端界面（Textual TUI）**：

```bash
uv run smallest-agent-tui
# 或
uv run python -m smallest_agent.ui.tui
```

- **编程式入口**：通过 [`AgentHarness.from_config()`](src/smallest_agent/harness.py) 驱动多会话流式对话（`stream_turn()` / `run_turn()`）。

### 4. 运行测试

- **离线全量测试**（使用 `FakeAdapter` 与 Mock client，无需 API Key，默认跳过真机冒烟）：

```bash
uv run pytest
```

- **可选真机冒烟测试**（需在 `.env` 或环境变量中配置有效 `OPENAI_API_KEY`）：

```bash
uv run pytest -m live
```

---

## 系统设计

详细设计契约见 [`docs/design/agent-loop.md`](docs/design/agent-loop.md)、[`docs/design/tools.md`](docs/design/tools.md) 与 [`docs/design/context-and-session.md`](docs/design/context-and-session.md)。

### 1. 五层严格单向无环架构

下层模块严禁反向导入上层模块：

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
    harness.py
        ▲
       ui/
```

- `config.py` / `types.py`：运行时与压缩水位配置、共享 Pydantic v2 不可变契约（消息、`AssistantEvent`、`AgentEvent`、`SessionEntry`、`DeterministicFacts`、`CancelToken`、`validate_protocol_sequence`）。
- `llm/`：`ProviderAdapter` 协议、[`ThinkStreamParser`](src/smallest_agent/llm/think_parser.py) 流式 `<think>...</think>` 状态机、[`OpenAIAdapter`](src/smallest_agent/llm/openai_adapter.py) 传输适配器与 [`FakeAdapter`](src/smallest_agent/llm/fake_adapter.py)。
- `tools/`：[`ToolRegistry`](src/smallest_agent/tools/registry.py) 注册期静态扁平 Schema 守卫与 9 个扁平原子异步工具。
- `runtime/`：无状态核心循环 [`run_loop()`](src/smallest_agent/runtime/loop.py) 与结构化日志 [`Tracer`](src/smallest_agent/runtime/tracer.py)。
- `session/`：append-only 多会话存储 [`SessionStore`](src/smallest_agent/session/store.py)、Prefix-Cache-First 上下文窗口重建与压缩 [`WindowContextBuilder`](src/smallest_agent/session/context.py)、轻量记忆管理 [`LightweightMemoryManager`](src/smallest_agent/session/memory.py)（严禁向上导入 `tools/`、`llm/`、`runtime/`、`harness.py` 或 `ui/`）。
- `harness.py`：唯一有状态编排入口 [`AgentHarness`](src/smallest_agent/harness.py) 与 [`TurnStream`](src/smallest_agent/harness.py)。
- `ui/`：[`errors.py`](src/smallest_agent/ui/errors.py)（人类可读错误与压缩提示格式化）、[`cli.py`](src/smallest_agent/ui/cli.py) 与 [`tui.py`](src/smallest_agent/ui/tui.py)（仅通过 `AgentHarness` 与 `types.py` 交互，不直接导入 `session/` 等下层模块）。

### 2. 无状态 `loop.py` + 有状态 `harness.py`

- **`runtime/loop.py`（`run_loop`）**：纯无状态 4 步异步生成器，仅接收只读 `AgentContext`、`ProviderAdapter`、`ToolRegistry` 与 `CancelToken`，不持有会话状态，不执行任何磁盘 I/O。
- **`harness.py`（`AgentHarness` / `TurnStream`）**：按 `session_id` 持有 `asyncio.Lock`（同一会话串行落盘，不同会话并发隔离），统一负责记忆召回、`<system-reminder>` 组装、上下文重建、驱动 `run_loop()`、轮次间增量压缩检查、`CONTEXT_LENGTH_EXCEEDED` 强制压缩恢复、向前端实时转发 `AgentEvent`、写入 `traces.jsonl` 与持久化 `session.jsonl`。

### 3. `ProviderAdapter` 窄口与双层事件流

1. **Layer 1（`AssistantEvent`）**：`ProviderAdapter.stream(req)` 将底层流式分片与 `<think>...</think>` / `reasoning_content` 统一归一化为 `ThinkingDelta`、`TextDelta`、`ToolCallDelta` 与聚合终态 `AssistantDone`。`OpenAIAdapter` 禁用 SDK 内置重试（`max_retries=0`），仅在**首包产出前**对可重试错误（429/5xx/超时/连接异常）做指数退避重试；若**流中已吐出增量后**断流或超时，绝不静默重试，直接抛出 `ProviderError(partial=True)` 交由循环收敛；若服务端返回上下文超限（`400/413/422` 或 `context_length_exceeded` 等信号），归一化为非重试 `ProviderError(code="CONTEXT_LENGTH_EXCEEDED")` 交由 `TurnStream` 触发强制压缩恢复。
2. **Layer 2（`AgentEvent`）**：`run_loop()` 与 `TurnStream` 将响应、工具执行与上下文压缩封装为生命周期事件树：`TurnStartEvent` ↔ `TurnEndEvent`、`StepStartEvent` ↔ `StepEndEvent`、`AssistantStartEvent` ↔ `AssistantEndEvent`、`ToolStartEvent` ↔ `ToolEndEvent`（含可选 HITL `ToolApprovalRequestedEvent` / `ToolApprovalResolvedEvent`）以及 `ContextCompactedEvent`。

### 4. 四阶段工具 Pipeline、原子工具与游标分页截断

`run_loop()` 中的每个工具调用依次经过 4 阶段流水线（默认按步骤顺序执行，保障事件有序与 `todos.json` 写安全）：

- **Stage 0（调度前取消检查）**：若已取消，跳过 `ToolStartEvent`，直接发出 `ToolEndEvent(..., skipped=True)`。
- **Stage 1（查表与强类型校验）**：通过 `ToolRegistry.get()` 与 `validate_call()` 校验参数；若为未知工具、JSON 畸形或参数非法，清洗 Pydantic `ValidationError` 并返回带 `error_code` 与自愈 `hint` 的 `ToolResult`。
- **Stage 2（权限与 HITL 门控）**：通过 `ToolPermissionPolicy`（`ALLOW` / `DENY` / `ASK`）与 `ToolApprovalGate` 控制，在等待人工确认期间同步竞争 `CancelToken`。
- **Stage 3（受控超时执行）**：`asyncio.wait_for` 竞争 `CancelToken`，将超时与业务异常统一收敛为结构化 `ToolResult`。

`ToolRegistry.register()` 强制**静态扁平 Schema 守卫**：禁止 `$defs` / `$ref`、嵌套 `object` 与自由 `dict`，要求每个字段带 `Field(description=...)` 并渲染五段式 `ToolPromptSpec`。内置 9 个原子工具：

- 只读计算与检索：`calculator`（安全 AST 求值，禁用 `eval`）、`weather`（Mock）、`search`（Mock）
- 工作区文档（限制在 `cwd` 内并拦截路径穿越，详见 [`src/smallest_agent/tools/read_docs.py`](src/smallest_agent/tools/read_docs.py)）：
  - **`read_docs` 游标续读**：同时受 `max_lines`（`1..300`，默认 `120`）与 `max_chars`（`200..6000`，默认 `6000`）双重预算控制；支持 `cursor='<line>:<char_offset>'`（1-based 行号、0-based 行内字符偏移，优先于 `start_line`），既支持常规多行边界截断，也支持超长单行切分（`part @offset=...`）。截断时在输出尾部固定附带 `[TRUNCATED: ... To continue reading, call read_docs(path=..., cursor=...).]`，确保总返回体始终小于 `max_tool_output_chars=8000` 而不被传输层盲截。
  - **`list_docs` 目录分页**：支持扁平参数 `cursor`（`>= 0`，默认 `0`）与 `limit`（`1..500`，默认 `200`），超出页上限或字符预算时在尾部输出 `[TRUNCATED: showing ... of ... files. Call list_docs(subdir=..., cursor=...) to continue.]`。
  - **线协议一次性兜底**：其余未内置分页的工具通过 `ToolResult.to_llm_content(max_chars=...)` 在首次进入线协议时确定性截断并附带续读/缩窄查询提示，后续轮次不再二次改写历史 `ToolMessage`。
- 会话隔离待办（写入 `<cwd>/.smallest-agent/sessions/<session_id>/todos.json`）：`todo_add`、`todo_list`、`todo_complete`、`todo_delete`

### 5. 三检查点协作式取消与 `max_steps` 收敛

通过 `TurnStream.cancel()` 触发 `CancelToken`，统一在 `loop.py` 的 3 个安全检查点协作收口：

1. **检查点 1（Step 入口）**：调用 `adapter.stream()` 前检测取消，直接退出循环并收敛为 `TurnEndEvent(status="interrupted")`。
2. **检查点 2（LLM 流式接收中）**：竞争 `cancel.wait()`；一旦触发立即关闭底层流，丢弃未成形的半截 `tool_call` 碎片，保留已产出文本为 `AssistantMessage(interrupted=True)`。
3. **检查点 3（工具调度与执行边界）**：终止当前工具任务后，调用 `reconcile_interrupted_tool_calls()` 为当前及同一步其余未执行工具补齐空结果 `ToolResult(ok=False, output="", error_code="INTERRUPTED", error="用户中断", interrupted=True)`（未启动的工具 `skipped=True`），确保 `AssistantMessage.tool_calls` 与 `ToolMessage` 严格 1:1 配对。

当达到 `max_steps` 且末步模型仍返回 `tool_calls` 时，同样先执行该批工具并生成配对 `ToolMessage`，再以 `status="max_steps"` 退出。

### 6. Prefix-Cache-First 上下文管理、增量压缩与超窗恢复

完整契约见 [`docs/design/context-and-session.md`](docs/design/context-and-session.md) 与 [`src/smallest_agent/session/context.py`](src/smallest_agent/session/context.py)：

- **Session 级冻结 `system_prompt`**：创建会话时将 `system_prompt` 快照写入 `SessionHeaderEntry.system_prompt`（旧版空快照回退至当前 `base_system_prompt`），整条会话不再每轮动态改写顶层 `system_prompt`，最大化复用 KV Prefix Cache。
- **Strict Append-Only 历史**：取消按轮次距离事后改写旧 `ToolMessage` 正文的做法；在压缩发生前，已写入 `session.jsonl` 的 `MessageEntry` 入窗字节严格保持 append-only 不变。
- **轮次间 75% 增量结构化压缩**：
  - 在每一轮完整闭环落盘后，使用当轮实测 `usage`（经 `estimate_calibrated_tokens()` 标定）评估窗口水位；达到 `compaction_trigger_ratio`（默认 `75%`）时，复用刚热完的前缀缓存剥离最近 `compaction_protected_turns`（默认 `2`）个完整原子轮次发起压缩（若活跃轮次 `k == 2` 则保留最近 1 轮；`k == 1` 时 `first_kept_entry_id == ""` 锚定下一轮新 `UserMessage`）。
  - 压缩输出固定 4 节模板（`## Goal & Constraints`、`## Decisions & State Evolution`、`## Completed Work`、`## Active Context & Open Items`）；二次及以上增量压缩（`revision >= 2`）执行 `ADD / MODIFY / DELETE`，并在 `## Decisions & State Evolution` 中显式保留 `A -> B` 状态演变，禁止静默覆盖。
- **`DeterministicFacts` 确定性事实尾部**：由 `extract_deterministic_facts()` 从被压缩轮次的 `ToolMessage.metadata`、路径/URL 正则及 `todos.json` 权威状态无损提取 `files_read`、`dirs_listed`、`todo_refs`（含状态演进）、`tool_facts` 与 `referenced_paths`，作为 `<deterministic_facts>...</deterministic_facts>` 附着于 `<compaction_summary>` 尾部，防止路径、行号、游标、数值与待办状态失真。
- **50% 滑动窗口降级**：仅当**轮次间常规阈值压缩（`trigger="threshold"`）**超时、报错、输出为空/缺失必需 4 节标题或压缩后仍未降到触发阈值以下时，才按原子轮次从头部逐轮弹出，直到估算 Token `<= compaction_low_watermark_ratio`（默认 `50%`），落盘 `CompactionEntry(mode="sliding_window")` 并在下一轮注入 `<system-reminder>` 提示模型按需回查。
- **模型侧超窗（`CONTEXT_LENGTH_EXCEEDED`）强制压缩与可读报错**：
  - 当底层模型返回 `CONTEXT_LENGTH_EXCEEDED` 时，[`TurnStream`](src/smallest_agent/harness.py) 调用 `WindowContextBuilder.force_compact_on_overflow()` 执行 1 次强制结构化压缩（**严禁降级滑动窗口**，必要时按保护 `2 -> 1 -> 0` 轮次收缩），保留当前轮已闭合步骤并继续执行剩余步数；
  - 若无历史可压、强制压缩失败或重试仍超窗，则收敛为 `CONTEXT_OVERFLOW_COMPACTION_FAILED`，经 [`src/smallest_agent/ui/errors.py`](src/smallest_agent/ui/errors.py) 的 `format_user_error()` 在 TUI `#chat-log` / `#status-bar` / `#inspector-log` 与 CLI 中展示清晰可读的中文提示。

### 7. 持久化事实、`traces.jsonl` 与 TUI 状态重建

所有运行时状态锚定在工作目录 `cwd` 下按 `session_id` 隔离：

```text
<cwd>/.smallest-agent/sessions/<session_id>/
├── session.jsonl   # append-only SessionEntry 持久化事实
├── todos.json      # 该会话独立的待办存储
└── traces.jsonl    # 运行时诊断事件日志（默认跳过逐 token delta）
```

- **`SessionEntry` vs `AgentEvent`**：`AgentEvent` 仅在内存中驱动流式展示；`session.jsonl` 追加写入 4 种 `SessionEntry`（`SessionHeaderEntry`、`MessageEntry`、`CompactionEntry`、`MemoryEntry`）。重启或切换会话时，上下文构建器消费全部有效记录重建窗口，UI 通过 `get_chat_history()` 仅渲染纯净 `UserMessage.content`、`AssistantMessage.content` 与可选 `CompactionEntry` 压缩分割线，不让 `<system-reminder>`、`<compaction_summary>` 或工具中间产物污染聊天主区。
- **TUI 多 Session 状态重建**：[`ui/tui.py`](src/smallest_agent/ui/tui.py) 在新建、切换或重启恢复 Session 时，基于持久化 `session.jsonl`、`todos.json` 与 `traces.jsonl` 重建全套多窗格视图——聊天主区恢复纯净对话历史、压缩分割线与 `[Error]` 提示，状态栏实时同步上下文水位百分比，Inspector 面板同步展示当前生效结构化 `Summary` + `DeterministicFacts`、隔离 `todos.json` 待办、持久化 `MemoryEntry` 与历史 `[thought]` / `[tool:start]` / `[tool:end]` / `[context_compacted]` / `[error]` trace。
- **`thought` 隔离原则**：[`AssistantMessage`](src/smallest_agent/types.py) 在模型定义上显式排除 `thought` 字段。思考过程仅通过 `ThinkingDeltaEvent` / `AssistantEndEvent.thought` 实时展示并落盘到 `traces.jsonl`，不会进入对话历史与后续 Prompt。

---

## Memory 的召回时机与放置方式

对应 [`src/smallest_agent/harness.py`](src/smallest_agent/harness.py)、[`src/smallest_agent/session/memory.py`](src/smallest_agent/session/memory.py) 与 [`src/smallest_agent/session/context.py`](src/smallest_agent/session/context.py) 的实现（参见 [`docs/design/context-and-session.md`](docs/design/context-and-session.md) 第 6 节）：

### 1. 召回与写入时机

- **每轮执行前召回（`TurnStream._drive` 组装上下文前）**：
  1. 在取得当前 `session_id` 的会话锁并确保会话存在（冻结 `SessionHeaderEntry.system_prompt`）后，调用 `LightweightMemoryManager.recall(session_id, user_input, store=self._store)`。
  2. 从 `session.jsonl` 读取该会话历史中的 `MemoryEntry`，按规范化文本去重后，结合 `user_input` 与记忆内容的关键词重合度（ASCII 词元与中文双字/单字切分）及时间戳时效性降序打分，返回前 `top_k`（默认 5）条记忆。
  3. 将召回结果填入随后发出的 `TurnStartEvent.recalled_memories`，供 UI 与 `traces.jsonl` 观测。
- **每轮结束后提取写入（`TurnEndEvent` 捕获时）**：
  - 当 `TurnResult.status` 为非 `error` / 非 `interrupted` 时，调用 `LightweightMemoryManager.record_turn()` 从含记忆线索词（如「记住」「偏好」「以后」「我是」 / `remember`, `prefer`, `my name is` 等）的用户输入，以及成功的 `todo_add`、`read_docs` 工具 `metadata` 锚点中提取新记忆，经去重和截断（默认 280 字符）后作为 `MemoryEntry` 追加写入 `session.jsonl`。

### 2. 放置方式演变：`UserMessage.reminders` append-only `<system-reminder>`

- **为什么不再放在顶层 `system_prompt`**：旧版将动态召回的 `## Memory` 与变化的 `## Conversation Summary` 拼入顶层 `system_prompt`，导致每轮只要记忆或摘要变化，请求最前端字节就会被改写，从而击穿推理服务端的 **KV Prefix Cache**。
- **现行 Prefix-Cache-First 放置方式**：
  1. 顶层 `system_prompt` 在创建 Session 时冻结写入 `SessionHeaderEntry.system_prompt`，全会话保持不可变。
  2. 本轮召回的 `MemoryEntry`（按 `- [Memory] [<source> | <timestamp>] <content>` 格式化）连同三类真实状态变化提醒——Todo 变更或恢复/压缩后的未完成 Todo 快照、上一轮异常结束边界（`interrupted` / `max_steps` / `error` / `incomplete`）以及滑动窗口降级提醒——由 `build_turn_reminders()` 统一组装为 append-only `<system-reminder>`，写入**当轮最新 `UserMessage.reminders`** 并随 `MessageEntry` 持久化到 `session.jsonl`。
- **既保前缀缓存又抗压缩，且 UI 隔离**：
  - **前缀缓存命中**：所有历史消息（含过往轮次的 `UserMessage.reminders`）一经落盘即永不改写，重放时 `UserMessage.to_llm_content()` 产生 100% 确定性的字节序列；新增提醒只出现在最新一轮末尾。
  - **抗压缩语义不减**：最新受保护轮次的 `UserMessage.reminders` 随保留区完整留在上下文中；同时原始 `MemoryEntry` 持久化在 `session.jsonl`（不因历史消息压缩而丢失），每一轮都会按需重新召回并注入当轮最新 `UserMessage.reminders`。
  - **UI 双视图隔离**：`UserMessage.to_llm_content()` 仅在线协议发送给 LLM 时拼装 `<compaction_summary>` 与 `<system-reminder>`；TUI 聊天主区与 CLI `/history` 仅渲染纯净 `UserMessage.content`，不会向用户气泡暴露系统提醒标签。
