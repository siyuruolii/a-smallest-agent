# a-smallest-agent

从零实现的最小可用异步流式 Agent Runtime（Python 3.13 + Pydantic v2 + `openai.AsyncOpenAI`），不依赖任何外部 Agent 框架（无 `langgraph` / `openhands` / `openclaw` / `PI` / Assistants API）。

---

## 运行方式

### 1. 环境与安装

- **Python**：3.13+
- **包管理**：[`uv`](https://docs.astral.sh/uv/)

```bash
uv sync

# 可选：全局安装 `asa` 命令，之后可在任意工作目录直接运行 `asa`
uv tool install -e .
```

### 2. 配置方式与优先级（支持可视化引导与多模型切换）

首次在非 `--demo` 模式下运行 `asa` 或 `asa cli` 时，若未检测到有效 `OPENAI_API_KEY`，会自动进入**初始化配置界面**（支持 OpenAI / DeepSeek / Custom 一键预设与密钥掩码输入），保存后立即生效并直接进入对话；已配置用户可通过 `asa config`、`asa models`、TUI 内 `Ctrl+,` / `F2`（侧边栏 `Settings` / `Models` 按钮）或 CLI `/config` / `/model` 管理多个模型配置档并即时热切换。

全局配置默认持久化在 `~/.smallest-agent/config.env` 与 `~/.smallest-agent/models.json`（分别可通过 `SMALLEST_AGENT_CONFIG_PATH` / `SMALLEST_AGENT_MODELS_PATH` 覆盖）；也可以继续使用项目级 `.env`（可复制 [.env.example](.env.example) 为 `.env` 并填入凭证，`.env` 与 `.smallest-agent/` 已列入 [.gitignore](.gitignore)）。

配置加载优先级：**命令行 `--profile` > 环境变量 > 当前工作区 `.env` > `~/.smallest-agent/config.env` / `models.json` > 代码默认值**；在 TUI `Models` 或 CLI `/model` 中显式切换模型时会在当前会话立即生效。

支持通过 `.env` / `config.env` 或环境变量配置的字段定义于 [`src/smallest_agent/config.py`](src/smallest_agent/config.py)（`AgentConfig`）：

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
| `MEMORY_RECALL_TOP_K` | `5` | 每轮最多召回的记忆条数（`>= 0`） |
| `MEMORY_RECALL_MIN_SCORE` | `0.25` | 记忆召回的最低关键词重合系数阈值（`(0.0, 1.0]`，宁缺毋滥） |

### 3. 启动 `asa`（CLI / TUI / Config）

```bash
# 默认启动原生异步终端界面（Textual TUI；新用户将自动进入初始化配置）
uv run asa
# 若已执行 `uv tool install -e .`，在任意目录直接运行：
asa

# 显式指定子命令
uv run asa tui                  # 启动 Textual TUI（F2 / Models 切换模型，Ctrl+, 打开设置）
uv run asa --profile deepseek   # 使用指定模型配置档启动（覆盖环境变量）
uv run asa cli                  # 启动轻量异步命令行 REPL（支持 /model 与 /config）
uv run asa config               # 打开可视化配置界面（--cli 强制终端向导，--show 查看生效来源）
uv run asa models               # 列出、新增、切换、删除多模型配置档（list / add / use / remove）

# 离线演示模式（内置脚本化 Demo Adapter，无需 API Key）
uv run asa --demo
uv run asa cli --demo

# 兼容别名（等价于 asa cli / asa tui）
uv run smallest-agent
uv run smallest-agent-tui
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
| **界面层** | [`ui/`](src/smallest_agent/ui/asa.py)（`asa.py`, `errors.py`, `cli.py`, `config_cli.py`, `tui.py`, `tui_views.py`, `config_tui.py`, `models_tui.py`） | 仅通过 `AgentHarness`、`config.py` 与 `types.py` 交互：统一 `asa` 入口、首启初始化/多模型管理与热切换、可读中文错误格式化、薄 async CLI 与原生 async Textual TUI 多会话重建 |

### 2. 核心设计要点概览

- **无状态 Loop + 有状态 TurnStream**：[`run_loop()`](src/smallest_agent/runtime/loop.py) 不持有会话状态也不做磁盘 I/O；[`TurnStream`](src/smallest_agent/turn_stream.py) 持有 per-session `asyncio.Lock`，将每步闭合结果按 `validate_protocol_sequence()` 校验后批量落盘。
- **双层事件流与 `thought` 隔离**：`ProviderAdapter` 产出 4 种 `AssistantEvent`，`run_loop()` 与 `TurnStream` 产出成对闭合的 `AgentEvent`（含 `ContextCompactedEvent`）；[`AssistantMessage`](src/smallest_agent/types.py) 显式排除 `thought`，思考过程仅实时展示并写入 `traces.jsonl`。
- **4 阶段工具 Pipeline 与游标截断**：[`tool_pipeline.py`](src/smallest_agent/runtime/tool_pipeline.py) 执行「调度前取消 → 注册表/参数校验 → 权限/HITL → 超时执行」，并在中断时由 `reconcile_interrupted_tool_calls()` 补齐 1:1 `ToolMessage`；[`read_docs.py`](src/smallest_agent/tools/read_docs.py) 通过 `max_chars=6000` 与 `cursor` 分页控制返回体，配合 `ToolResult.to_llm_content(max_chars=...)` 一次性兜底。
- **Prefix-Cache-First 与增量压缩**：会话创建时冻结 `SessionHeaderEntry.system_prompt`，历史 `MessageEntry` 入窗保持 append-only；每轮闭环后在 75% 水位触发复用热前缀的 4 节增量结构化压缩（保留最近 2 轮、`revision >= 2` 显式保留 `A -> B` 演进，附带 `DeterministicFacts`），失败降级 50% `sliding_window`；模型返回 `CONTEXT_LENGTH_EXCEEDED` 时执行 1 次禁止滑动窗口的强制结构化压缩恢复。
- **工作区持久化与 TUI 重建**：状态按 `session_id` 隔离保存在 `<cwd>/.smallest-agent/sessions/<session_id>/{session.jsonl, memory.md, todos.json, traces.jsonl}`；[`ui/tui_views.py`](src/smallest_agent/ui/tui_views.py) 在新建、切换与重启时重建聊天历史、压缩分割线、水位、摘要、待办、记忆与历史 Trace。

---

## Memory 的召回时机与放置方式

对应 [`src/smallest_agent/turn_stream.py`](src/smallest_agent/turn_stream.py)、[`src/smallest_agent/session/memory.py`](src/smallest_agent/session/memory.py)、[`src/smallest_agent/session/store.py`](src/smallest_agent/session/store.py)、[`src/smallest_agent/session/reminders.py`](src/smallest_agent/session/reminders.py) 与 [`src/smallest_agent/session/context.py`](src/smallest_agent/session/context.py) 的实现（详见 [`docs/context-and-session.md`](docs/context-and-session.md) 第 6 节）：

### 1. 存储位置与写入时机（`memory.md`）

- **独立可编辑文件 `<cwd>/.smallest-agent/sessions/<session_id>/memory.md`**：与 `session.jsonl` / `todos.json` 同级按会话隔离；记忆不再写入 `session.jsonl`。用户可直接打开 `memory.md` 增、删、改条目、标题或注释（无元数据前缀的普通列表行如 `- 偏好用 uv 跑测试` 也会被解析），自动追加写入采用原子写且保留用户原有内容。
- **每轮结束后提取写入（`TurnEndEvent` 收尾前）**：
  - 当 `TurnResult.status` 为非 `error` / 非 `interrupted` 时，调用 `LightweightMemoryManager.record_turn()` 仅从含记忆线索词（如「记住」「偏好」「以后」「我是」 / `remember`, `prefer`, `my name is` 等）的 `user_input` 提取新记忆（`todo_add` / `read_docs` 工具状态改由 `todos.json` 与 `DeterministicFacts` 承接，不再写入记忆），经去重和截断（默认 280 字符）后以 `- [user_input | <timestamp>] <content>` 原子追加到 `memory.md`。

### 2. 召回时机与「宁缺毋滥」阈值策略

- **每轮执行前召回（`TurnStream` 组装上下文前）**：
  1. 在取得当前 `session_id` 的会话锁并冻结会话头后，调用 `LightweightMemoryManager.recall(session_id, user_input, store=self._store)`。
  2. 从 `memory.md` 解析并去重全部 `MemoryItem`（后行覆盖同行重复），对 `user_input` 与 `item.content` 提取去噪关键词（过滤英文停用词及常见中文虚词/套话，仅保留有效词元与中文双字切分）。
  3. 计算重合系数 `score = len(matched) / min(len(query_tokens), len(mem_tokens))`，严格过滤 `score >= memory_recall_min_score`（默认 `0.25`）的条目后按相关性降序返回最多 `top_k`（默认 5）条；无重合或未达阈值直接返回 `[]`，绝不强塞无关记忆。
  4. 将召回结果填入随后发出的 `TurnStartEvent.recalled_memories`，供 UI 与 `traces.jsonl` 观测。

### 3. 放置方式：`UserMessage.reminders` append-only `<system-reminder>`

- **为什么不放在顶层 `system_prompt`**：若每轮将动态召回的记忆或摘要拼入顶层 `system_prompt`，只要记忆或摘要变化就会改写请求最前端字节，击穿推理服务端的 **KV Prefix Cache**。
- **现行 Prefix-Cache-First 放置方式**：
  1. 顶层 `system_prompt` 在创建 Session 时冻结写入 `SessionHeaderEntry.system_prompt`，全会话保持不可变。
  2. 仅当本轮召回非空时，将召回的 `MemoryItem`（格式化为 `- [Memory] [<source> | <timestamp>] <content>` 或 `- [Memory] [<source>] <content>`）连同 Todo 变更/快照、上一轮异常结束边界（`interrupted` / `max_steps` / `error` / `incomplete`）以及滑动窗口降级提醒，由 `build_turn_reminders()` 组装为 append-only `<system-reminder>`，写入**当轮最新 `UserMessage.reminders`** 并随 `MessageEntry` 持久化到 `session.jsonl`；未召回时不产生任何记忆提醒噪音。
- **核心收益**：
  - **前缀缓存命中**：历史轮次的 `UserMessage.reminders` 一经落盘即永不改写，重放时 `UserMessage.to_llm_content()` 产生 100% 确定性的字节序列，新增提醒仅出现在最新一轮末尾。
  - **抗压缩语义**：原始记忆独立持久化在 `memory.md`（不因历史消息压缩而丢失），每轮均按需跨阈值重新召回并注入当轮最新 `UserMessage.reminders`。
  - **UI 双视图隔离**：`UserMessage.to_llm_content()` 仅在线协议发送给 LLM 时拼装 `<compaction_summary>` 与 `<system-reminder>`；TUI 聊天主区与 CLI `/history` 仅渲染纯净 `UserMessage.content`。
