# AI Prompt 与问题解决记录

本文档记录 `a-smallest-agent` 从设计到实现过程中的关键 AI 辅助 Prompt 思路、架构决策取舍，以及开发与测试验证中实际排查解决的问题。所有文件、符号与测试结论均对应当前仓库实际实现。

---

## 1. AI 辅助开发与 Prompt 演进摘要

开发采用「先定数据契约与分层边界 → 垂直切片（Tracer Bullet）逐层落地 → 全量离线单测守门」的节奏，核心 Prompt 约束分为 4 个阶段：

1. **架构与契约设计阶段（`8110e01` → `7711b88`）**
   - **Prompt 核心要求**：从零构建 Agent Runtime（禁止引入任何 Agent 框架），强制 5 层严格单向无环依赖，提前拆分 `config`/`types`、`llm/`、`tools/`、`runtime/`、`session/`、`harness.py`、`ui/` 边界，避免出现单体 `agent.py`；同步产出设计文档 [`docs/design/agent-loop.md`](design/agent-loop.md) 与 [`docs/design/tools.md`](design/tools.md)。
   - **收敛产出**：确定不可变 Pydantic v2 契约（[`src/smallest_agent/types.py`](../src/smallest_agent/types.py)）与核心验证矩阵。
2. **核心循环与工具体系阶段（`7711b88` → `e68adb4`）**
   - **Prompt 核心要求**：先以 `calculator` 工具打通 `run_loop()` 最小闭环（Slice 1），再补齐 Stage 2 HITL 门控与 3 检查点协作取消（Slice 2），最后扩充至 9 个扁平原子工具并执行注册期静态 Schema 守卫（Slice 3）。
3. **流式传输与有状态编排阶段（`01849c3` → `cd15e99`）**
   - **Prompt 核心要求**：`OpenAIAdapter` 严格隔离「首包前重试」与「流中禁止静默重试」；`ThinkStreamParser` 处理 `<think>...</think>` 跨分片切分；`SessionStore` + `WindowContextBuilder` + `LightweightMemoryManager` + `AgentHarness` 落地 append-only `session.jsonl`、`traces.jsonl`、多会话并发隔离与记忆固定槽位注入。
4. **交付文档与真机冒烟阶段（Slice 7）**
   - **Prompt 核心要求**：提供仅含安全占位符的 `.env.example`、默认离线自动跳过的 `@pytest.mark.live` 真机冒烟测试、以及精确对应真实代码符号的中文 `README.md` 与 `docs/ai-log.md`。

---

## 2. 关键架构决策与取舍

| 决策项 | 选定方案 | 替代方案与放弃原因 |
|---|---|---|
| **Loop 执行模型** | `run_loop()` 作为无状态异步生成器（`AsyncIterator[AgentEvent]`），状态与 I/O 收口至 `AgentHarness` | 同步 `while` 循环或带状态的 `Agent` 类：难以支持实时流式渲染、原生异步 Textual UI 与确定性单测注入 |
| **事件与持久事实分离** | 瞬时 `AgentEvent`（成对 `Start`/`End`）vs append-only `SessionEntry`（`session.jsonl`）vs `TraceRecord`（`traces.jsonl`） | 单一全量覆写 `session.json`：写入非原子、难以同时支撑「UI 仅渲染 user/assistant」与「重启无损重建上下文」 |
| **协作式取消机制** | `CancelToken`（`asyncio.Event`）+ `loop.py` 内 3 个安全检查点统一收口 | 直接在外部取消协程任务：容易在 `tool_call` 与 `ToolMessage` 之间留下悬空状态，破坏后续请求协议合法性 |
| **工具并发策略** | 单步内多个 `tool_calls` 默认顺序执行（接口保持 `async`） | 默认 `asyncio.gather` 并发执行：容易打乱事件流确定性并引发同会话 `todos.json` 并发写竞态 |
| **Tool Schema 设计** | 9 个扁平原子工具 + 注册期静态 Schema 守卫（禁止嵌套对象与自由 `dict`）+ `ValidationError` 自愈清洗 | 单一复杂 `todo` 动作枚举 + 嵌套参数：模型幻觉率高且在部分 OpenAI 兼容网关上易触发 Schema 解析失败 |
| **思考过程与记忆隔离** | `AssistantMessage` 显式不含 `thought`；`system_prompt` 独立于 `messages`，`## Memory` 置于固定顶部槽位 | 将 `thought` 存进助手消息或把记忆塞入普通 `user`/`system` 历史消息：会污染后续推理或被窗口压缩裁掉 |

---

## 3. 问题排查与解决记录

### 问题 1：`<think>...</think>` 流式切分中的跨分片标签与伪 `<` 字符
- **现象**：流式返回的增量文本可能把 `<think>` 或 `</think>` 拆在相邻两个 chunk 中，而正文中的数学比较（如 `a < b`）也包含 `<`，若直接整段缓冲会阻塞实时输出，若直接放行则会漏出标签碎片。
- **解决**：在 [`src/smallest_agent/llm/think_parser.py`](../src/smallest_agent/llm/think_parser.py) 实现两状态有限状态机（`NORMAL` / `IN_THINK`），仅保留与目标标签前缀匹配的尾部切片（最多 `len(tag) - 1` 字符），一旦下一个字符分歧（如 `<` 后跟空格）立即放行正文；流结束或取消时调用 `flush()` 清空尾部缓冲确保零丢字。
- **验证**：[`tests/test_think_parser.py`](../tests/test_think_parser.py) 覆盖单字符切分、随机分片、`a < b`、`<<think>` 与未闭合 `<think>` 刷新，8 项用例全部通过。

### 问题 2：OpenAI 流式请求重试导致 UI 重复吐字
- **现象**：若直接依赖 `openai` SDK 默认重试或对整次请求做重试，当流已产出部分文本后发生断流或空闲超时时，重试会导致前端收到重复且错乱的片段。
- **解决**：在 [`src/smallest_agent/llm/openai_adapter.py`](../src/smallest_agent/llm/openai_adapter.py) 创建客户端时显式设置 `max_retries=0` 关闭 SDK 重试，并用 `yielded_any` 标记区分状态：仅在 `yielded_any=False`（首包产出前）且异常为可重试类型（429/5xx/超时/连接错误）时执行指数退避重试；一旦 `yielded_any=True`，任何异常或单分片超时均直接抛出 `ProviderError(retryable=False, partial=True)` 交由 `loop.py` 优雅收敛为 `error` 终态。
- **验证**：[`tests/test_openai_adapter.py`](../tests/test_openai_adapter.py) 覆盖 429 首包前退避重试成功、401 不重试、以及流中异常与空闲超时永不重试。

### 问题 3：单步多工具执行中途被取消时协议序列断裂
- **现象**：当模型在同一步返回 `[tc1, tc2, tc3]` 且执行到 `tc2` 时用户触发取消，若直接退出循环，持久化历史中会出现带有 3 个 `tool_calls` 但仅含 1 个 `ToolMessage` 的非法序列，导致下轮对话被 LLM 接口拒绝。
- **解决**：在 [`src/smallest_agent/runtime/loop.py`](../src/smallest_agent/runtime/loop.py) 的 Stage 3 竞争 `CancelToken`：取消正在执行的 `tc2` 后，调用 `reconcile_interrupted_tool_calls()` 为 `tc2` 及未启动的 `tc3` 统一构造 `ToolResult(ok=False, output="", error_code="INTERRUPTED", error="用户中断", interrupted=True)`，其中未启动的 `tc3` 不发 `ToolStartEvent`、直接发 `ToolEndEvent(..., skipped=True)`；同时 [`harness.py`](../src/smallest_agent/harness.py) 仅在 `StepEndEvent` 收到且通过 `validate_protocol_sequence()` 校验后才批量落盘该步消息。
- **验证**：[`tests/test_loop_slice2.py`](../tests/test_loop_slice2.py) 与 [`tests/test_session_and_harness.py`](../tests/test_session_and_harness.py) 验证中断后续聊可正常恢复且 `session.jsonl` 序列合法。

### 问题 4：`ToolMessage` 历史裁剪与多轮压缩后追问丢失关键 ID/路径
- **现象**：用户在前几轮创建待办或读取文档后，继续多轮对话触发上下文长度裁剪或压缩，后续追问（「把刚才那个待办标为完成」）若丢失 `todo_id` 或 `doc_path` 将无法准确定位。
- **解决**：在 [`src/smallest_agent/tools/`](../src/smallest_agent/tools/base.py) 各工具返回结构化 `metadata` 锚点（如 `todo_id`、`doc_path`、`start_line`/`end_line`、`city`、`expression`），并在 [`src/smallest_agent/session/context.py`](../src/smallest_agent/session/context.py) 按原子轮次（不拆散 `AssistantMessage` + `ToolMessage` 配对）执行裁剪：保留最近 `keep_recent_full_tool_turns`（默认 3）轮完整输出，对更早轮次超长的 `ToolMessage` 在截断正文的同时优先保留 `metadata` 锚点；触发折叠压缩时进一步写入 `CompactionEntry` 摘要并将 `## Memory` 独立保留在 `system_prompt` 顶部。
- **验证**：[`tests/test_context_and_memory.py`](../tests/test_context_and_memory.py) 验证跨 6+ 轮后的锚点保留、多轮折叠压缩及关键词+时效性记忆召回。

### 问题 5：工具安全边界与多会话并发写冲突
- **现象**：数学计算禁止使用 `eval`；文档读取需防止路径穿越；窗口 1 与窗口 2 并发使用待办工具不能互相串扰或写丢数据。
- **解决**：[`calculator.py`](../src/smallest_agent/tools/calculator.py) 基于 `ast.parse` 白名单求值；[`read_docs.py`](../src/smallest_agent/tools/read_docs.py) 使用 `Path.resolve().is_relative_to(cwd)` 校验并在目录遍历时跳过 `.git`/`.venv`/`.smallest-agent`；[`todo.py`](../src/smallest_agent/tools/todo.py) 按 `<cwd>/.smallest-agent/sessions/<session_id>/todos.json` 隔离存储并配合线程/协程锁保护并发写；[`harness.py`](../src/smallest_agent/harness.py) 为每个 `session_id` 分配独立 `asyncio.Lock`。
- **验证**：[`tests/test_calculator.py`](../tests/test_calculator.py)、[`tests/test_tools_slice3.py`](../tests/test_tools_slice3.py) 与 [`tests/test_session_and_harness.py`](../tests/test_session_and_harness.py) 均已通过验证。

---

## 4. 校验状态（全量离线校验）

- **离线自动化测试（`uv run pytest -v`）**：96 项离线用例全部通过，[`tests/test_live_smoke.py`](../tests/test_live_smoke.py) 在默认运行（未传入 `-m live`）时自动跳过，实际输出 `96 passed, 1 skipped`。
- **真机冒烟测试（`uv run pytest -m live -v`）**：需显式启用 `-m live` 并配置有效 API 凭证（Slice 7 实测输出 `1 passed, 80 deselected`，未配置有效密钥时自动跳过）。
- **模块范围说明**：覆盖 `.env.example`、[`tests/test_live_smoke.py`](../tests/test_live_smoke.py)、[`README.md`](../README.md)、`ui/`（CLI 与 Textual TUI）及 `tools/todo.py` / `tools/read_docs.py` 安全边界加固与本记录。
