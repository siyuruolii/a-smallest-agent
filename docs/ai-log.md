# AI Prompt 与问题解决记录

本文档记录 `a-smallest-agent` 从设计到实现过程中的关键 AI 辅助开发阶段、架构取舍，以及实际排查解决的问题。所有文件路径、符号与测试结论均对应当前仓库实现。

---

## 1. 开发演进阶段摘要

开发遵循「先定数据契约与分层边界 → 垂直切片（Tracer Bullet）逐层落地 → 全量离线单测守门」的节奏：

1. **架构与契约设计阶段（`8110e01` → `7711b88`）**
   - 从零构建 Agent Runtime（不引入任何外部 Agent 框架），确立 5 层严格单向无环依赖，分离 `config`/`types`、`llm/`、`tools/`、`runtime/`、`session/`、`harness` 与 `ui/`；产出不可变 Pydantic v2 契约（[`src/smallest_agent/types.py`](../src/smallest_agent/types.py)）及设计文档 [`docs/agent-loop.md`](agent-loop.md) 与 [`docs/tools.md`](tools.md)。
2. **核心循环与工具体系阶段（`7711b88` → `e68adb4`）**
   - 落地 `run_loop()` 无状态异步生成器、Stage 2 权限/HITL 门控、3 检查点协作式取消，以及 9 个扁平原子工具和注册期静态 Schema 守卫。
3. **流式传输、会话编排与 UI 阶段（`01849c3` → `8fb5cbf`）**
   - 落地 `OpenAIAdapter` 首包前重试与流中禁止静默重试、`ThinkStreamParser` 跨分片状态机、`SessionStore`、`LightweightMemoryManager`、`AgentHarness`、薄异步 CLI 与原生异步 Textual TUI，以及 `.env.example` 和 `@pytest.mark.live` 冒烟测试。
4. **Prefix-Cache-First 上下文管理 v2 阶段（`c165235` → `78e7db3`）**
   - 解决旧版“顶部动态槽位改写 `system_prompt` + 事后裁剪 3 轮前旧 `ToolMessage`”击穿 KV 前缀缓存的问题，见 [`docs/context-and-session.md`](context-and-session.md)：
     - 会话创建时冻结 `SessionHeaderEntry.system_prompt`，取消动态 `## Memory` / `## Conversation Summary` 顶部改写；
     - 取消跨轮事后改写旧 `ToolMessage`，改为 `read_docs` / `list_docs` 工具层游标分页截断（`max_chars=6000`）+ 线协议 `ToolResult.to_llm_content(max_chars)` 一次性兜底；
     - 将召回记忆、Todo 变化/快照、异常边界与降级提醒统一作为 append-only `<system-reminder>` 写入当轮 `UserMessage.reminders` 并落盘；
     - 落地轮次间 75% 增量 4 节结构化压缩（`revision >= 2` 保留 `A -> B` 演变）、程序提取 `DeterministicFacts`、50% 原子轮次 `sliding_window` 降级、`CONTEXT_LENGTH_EXCEEDED` 强制压缩恢复与可读中文报错（[`ui/errors.py`](../src/smallest_agent/ui/errors.py)），以及基于 `SessionStore.load_session_state()` 的 TUI 多会话状态重建。
5. **最小异常边界与鲁棒性加固阶段（`e8f7e96` / `49affed`）**
   - 在 `runtime/loop.py`、`session/store.py`、`runtime/tracer.py`、`turn_stream.py`（原 `harness.py`）与 `ui/` 补齐最小异常隔离边界：权限策略异常 fail-closed 为 `PERMISSION_DENIED`、非预期流异常收敛为 `ProviderError(code="INTERNAL_ERROR")`、JSONL 坏行/坏会话跳过、`Tracer` 写入 `OSError` 降级、非关键记忆/压缩钩子异常不阻断对话、步骤持久化或协议校验失败时保留已闭合步骤并释放会话锁，以及 UI 配置/会话参数/worker 异常统一经 `error_info_from_exception()` 呈现可读提示。
6. **仓库目录扁平化与模块拆分重构**
   - 将 `docs/design/*.md` 扁平化移至 `docs/` 并清理漂移文档；
   - 保持最多 1 层子包深度，将大文件拆分为单职责扁平兄弟模块并保留向后兼容重导出：
     - `session/context.py` → `session/{tokens,facts,reminders,compaction,context}.py`
     - `runtime/loop.py` → `runtime/{loop,tool_pipeline}.py`
     - `harness.py` → `harness.py` + `turn_stream.py`
     - `ui/tui.py` + `ui/cli.py` 工具输出格式化收口至 `ui/errors.py`，TUI 视图与状态重建抽离至 `ui/tui_views.py`

---

## 2. 关键架构决策与取舍

| 决策项 | 选定方案 | 替代方案与放弃原因 |
|---|---|---|
| **Loop 执行模型** | `run_loop()` 作为无状态异步生成器（`AsyncIterator[AgentEvent]`），状态与 I/O 收口至 `AgentHarness` / `TurnStream` | 同步 `while` 循环或带状态的 `Agent` 类：难以支持实时流式渲染、原生异步 Textual UI 与确定性单测注入 |
| **事件与持久事实分离** | 瞬时 `AgentEvent`（成对 `Start`/`End` + `ContextCompactedEvent`）vs append-only `SessionEntry`（`session.jsonl`）vs `TraceRecord`（`traces.jsonl`） | 单一全量覆写 `session.json`：写入非原子、难以同时支撑「UI 仅渲染 user/assistant」与「重启无损重建上下文」 |
| **前缀缓存与记忆放置** | 创建时冻结 `SessionHeaderEntry.system_prompt`；历史字节严格 append-only；记忆与状态提醒写入当轮 `UserMessage.reminders`（`<system-reminder>`） | 每轮改写顶层 `system_prompt` 中的 `## Memory` / `## Summary` 或事后修改 3 轮前旧 `ToolMessage`：每轮都会击穿服务端 KV Prefix Cache |
| **协作式取消机制** | `CancelToken`（`asyncio.Event`）+ `loop.py` 内 3 个安全检查点统一收口 | 直接在外部强杀协程任务：容易在 `tool_call` 与 `ToolMessage` 之间留下悬空状态，破坏后续请求协议合法性 |
| **工具并发策略** | 单步内多个 `tool_calls` 默认顺序执行（接口保持 `async`） | 默认 `asyncio.gather` 并发执行：容易打乱事件流确定性并引发同会话 `todos.json` 并发写竞态 |
| **Tool Schema 与大输出** | 9 个扁平原子工具 + 注册期静态 Schema 守卫 + `read_docs`/`list_docs` 游标分页截断 + `to_llm_content(max_chars)` 一次性兜底 | 单一复杂枚举参数或仅靠传输层盲截：易触发模型参数幻觉或丢失位置信息，且无法精准游标续读 |
| **思考过程隔离** | `AssistantMessage` 显式不含 `thought`，仅通过流事件实时展示并写入 `traces.jsonl` | 将 `thought` 存进助手消息：会污染后续推理上下文并浪费窗口配额 |

---

## 3. 问题排查与解决记录

### 问题 1：`<think>...</think>` 流式切分中的跨分片标签与伪 `<` 字符
- **现象**：流式返回的增量文本可能把 `<think>` 或 `</think>` 拆在相邻两个 chunk 中，而正文中的数学比较（如 `a < b`）也包含 `<`，整段缓冲会阻塞实时输出，直接放行则会漏出标签碎片。
- **解决**：在 [`src/smallest_agent/llm/think_parser.py`](../src/smallest_agent/llm/think_parser.py) 实现两状态有限状态机（`NORMAL` / `IN_THINK`），仅保留与目标标签前缀匹配的尾部切片（最多 `len(tag) - 1` 字符），一旦后续字符分歧立即放行正文；流结束或取消时调用 `flush()` 清空尾部缓冲确保零丢字。
- **验证**：[`tests/test_think_parser.py`](../tests/test_think_parser.py)。

### 问题 2：OpenAI 流式请求重试导致 UI 重复吐字与超窗信号识别
- **现象**：若依赖 `openai` SDK 默认重试，当流已吐出部分文本后断流或超时会导致前端重复吐字；而上下文超限错误（400/413/422）若被当成普通错误直接报错，会中断本可压缩恢复的长会话。
- **解决**：在 [`src/smallest_agent/llm/openai_adapter.py`](../src/smallest_agent/llm/openai_adapter.py) 显式设置 `max_retries=0`，仅在 `yielded_any=False`（首包前）且为可重试异常（429/5xx/超时/连接异常）时做指数退避重试；流中故障抛出 `ProviderError(retryable=False, partial=True)`；上下文超限统一归一化为 `ProviderError(code="CONTEXT_LENGTH_EXCEEDED", retryable=False)` 交由 [`turn_stream.py`](../src/smallest_agent/turn_stream.py) 执行单次强制结构化压缩恢复。
- **验证**：[`tests/test_openai_adapter.py`](../tests/test_openai_adapter.py)、[`tests/test_overflow_and_errors.py`](../tests/test_overflow_and_errors.py)。

### 问题 3：单步多工具执行中途被取消时协议序列断裂
- **现象**：模型在同一步返回 `[tc1, tc2, tc3]` 且执行到 `tc2` 时用户取消，若直接退出循环会导致持久化历史中 `tool_calls` 与 `ToolMessage` 数量不配对，下轮请求被服务端拒绝。
- **解决**：在 [`src/smallest_agent/runtime/loop.py`](../src/smallest_agent/runtime/loop.py) 与 [`src/smallest_agent/runtime/tool_pipeline.py`](../src/smallest_agent/runtime/tool_pipeline.py) 中竞争 `CancelToken`：取消正在执行的 `tc2` 后，调用 `reconcile_interrupted_tool_calls()` 为 `tc2` 及未启动的 `tc3` 统一构造 `ToolResult(ok=False, output="", error_code="INTERRUPTED", error="用户中断", interrupted=True)`（未启动工具 `skipped=True` 且不发 `ToolStartEvent`）；[`turn_stream.py`](../src/smallest_agent/turn_stream.py) 仅在 `StepEndEvent`（非 `error` 步）且通过 `validate_protocol_sequence()` 校验后才批量落盘该步消息。
- **验证**：[`tests/test_loop_slice2.py`](../tests/test_loop_slice2.py)、[`tests/test_session_and_harness.py`](../tests/test_session_and_harness.py)。

### 问题 4：动态历史裁剪击穿 KV Prefix Cache 与压缩后细节失真
- **现象**：旧方案把动态召回记忆和摘要塞入顶层 `system_prompt`，并按轮次距离事后改写 3 轮前旧 `ToolMessage` 正文，导致每轮前缀字节变化；同时宽行文档可能触发下游盲截，LLM 压缩摘要也容易丢失精确路径、行号与待办状态。
- **解决**：
  - [`session/store.py`](../src/smallest_agent/session/store.py) 在会话创建时冻结 `SessionHeaderEntry.system_prompt`；
  - [`tools/read_docs.py`](../src/smallest_agent/tools/read_docs.py) 在工具层以 `max_chars` / `max_lines` / `cursor` 预算截断并输出续读游标，配合 `ToolResult.to_llm_content(max_chars)` 一次性兜底；
  - [`session/compaction.py`](../src/smallest_agent/session/compaction.py) 与 [`session/facts.py`](../src/smallest_agent/session/facts.py) 在轮次间 75% 触发时复用热前缀生成 4 节增量摘要（保留 `A -> B` 演变）并附加程序提取的 `<deterministic_facts>`；常规压缩失败时按原子轮次降级至 50% `sliding_window`；
  - [`session/reminders.py`](../src/smallest_agent/session/reminders.py) 将召回 `MemoryEntry` 与动态状态提醒写入当轮 `UserMessage.reminders`，兼顾缓存不变性与抗压缩语义。
- **验证**：[`tests/test_read_docs_cursor.py`](../tests/test_read_docs_cursor.py)、[`tests/test_compaction_v2.py`](../tests/test_compaction_v2.py)、[`tests/test_context_and_memory.py`](../tests/test_context_and_memory.py)。

### 问题 5：工具安全边界、坏行容错与多会话并发隔离
- **现象**：数学求值禁用 `eval`；文档读取需拦截路径穿越与敏感目录；多会话并发不能写串 `todos.json` 或 `session.jsonl`；磁盘残留损坏 JSONL 行或非关键辅助钩子异常不应导致整个会话不可用。
- **解决**：[`calculator.py`](../src/smallest_agent/tools/calculator.py) 采用 `ast.parse` 白名单求值；[`read_docs.py`](../src/smallest_agent/tools/read_docs.py) 强制 `cwd` 边界检查并跳过 `.git`/`.venv`/`.smallest-agent`/`.env`（保留 `.env.example`）；[`todo.py`](../src/smallest_agent/tools/todo.py) 按 `session_id` 隔离存储并加锁；[`session/store.py`](../src/smallest_agent/session/store.py) 与 [`runtime/tracer.py`](../src/smallest_agent/runtime/tracer.py) 跳过损坏 JSONL 行并容忍 Tracer 写入 `OSError`；[`turn_stream.py`](../src/smallest_agent/turn_stream.py) 为每个 `session_id` 持有独立 `asyncio.Lock` 并在异常路径确保锁释放与步骤完整收敛。
- **验证**：[`tests/test_calculator.py`](../tests/test_calculator.py)、[`tests/test_tools_slice3.py`](../tests/test_tools_slice3.py)、[`tests/test_robustness.py`](../tests/test_robustness.py)。

---

## 4. 校验状态（离线全量基线）

- **离线自动化测试（`uv run pytest -q`）**：**`182 passed, 1 skipped`**（[`tests/test_live_smoke.py`](../tests/test_live_smoke.py) 在未传入 `-m live` 时默认跳过）。
- **真机冒烟测试（`uv run pytest -m live -v`）**：需显式启用 `-m live` 并在 `.env` 或环境变量中配置有效 `OPENAI_API_KEY`。
