# Agent Loop、Provider Adapter 与 Harness 架构设计

> Verified against: `main@49affed` + flat module layout (2026-12-16)

## 1. 架构概述与核心设计原则

- **无状态 Agent Loop（`runtime/loop.py` + `runtime/tool_pipeline.py`）**：核心循环实现为无状态异步生成器（`AsyncIterator[AgentEvent]`），仅接收外部组装好的只读 `AgentContext`、窄口 `ProviderAdapter`、工具注册表 `ToolRegistry` 与协作式 `CancelToken`。`loop.py` 不持有会话状态，不执行任何磁盘 I/O。
- **有状态编排层（`harness.py`）与流式驱动入口（`driver.py`）**：`driver.py` 提供统一运行入口 `chat()` / `run_chat()` 与极薄消费句柄 `TurnStream`（暴露 `async for`、`.cancel()` 与 `.result`），委托 `harness.py`（`AgentHarness`）执行单轮编排；`AgentHarness` 负责持会话锁、通过 `prepare_turn_context()` 组装上下文（读取 `SessionEntry` 重建窗口、召回记忆并生成 `<system-reminder>`）、调用 `loop.py`（`execute_turn()`）、执行轮次间压缩与超窗强制压缩恢复、向前端转发瞬时事件，并在内部统一收口 `traces.jsonl` 记录与 `session.jsonl` 持久化。
- **窄口 Provider Adapter（`llm/`）**：屏蔽不同 LLM Provider 的流式差异，将原始流式分片翻译为统一的助手事件流 `AssistantEvent`；`loop.py` 进一步将 `AssistantEvent` 与工具执行生命周期封装为对称的运行时事件流 `AgentEvent`。
- **瞬时事件与持久化事实分离**：`AgentEvent` 仅在内存中流转，驱动实时 UI 与过程追踪；最终持久化事实统一封装为 append-only 的 `SessionEntry` 写入 `session.jsonl`，重启时据此重建上下文窗口并支持前端按 `entry.type` 过滤渲染。

---

## 2. 分层架构与模块边界

强制执行严格单向无环依赖（下层绝不反向 import 上层，包结构最多 1 层子目录）：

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
    driver.py
        ▲
       ui/
```

### 目录结构

```text
src/smallest_agent/
├── config.py                  # Pydantic 运行时、上下文窗口与压缩水位配置（.env）
├── types.py                   # 领域消息、事件联合类型、SessionEntry、DeterministicFacts 与协议校验器
├── llm/
│   ├── base.py                # ProviderAdapter Protocol 与 ProviderError
│   ├── think_parser.py        # 流式 <think>...</think> 状态机（兼容原生 reasoning_content）
│   ├── openai_adapter.py      # 薄封装 AsyncOpenAI 流式传输、首包前重试、超窗识别与 tool_calls 聚合
│   └── fake_adapter.py        # 确定性脚本化 Adapter，支撑离线单测与无 Key 演示
├── tools/
│   ├── base.py                # ToolDefinition、ToolPromptSpec、AgentTool、ToolContext 与 ToolExecutionOutput/Error
│   ├── registry.py            # 工具注册、静态扁平 Schema 守卫、ToolDefinition 导出与参数校验原语
│   ├── calculator.py          # 安全 AST 数学表达式求值（禁用 eval）
│   ├── search.py              # Mock 异步搜索工具
│   ├── weather.py             # Mock 异步天气工具
│   ├── todo.py                # 按 session_id + cwd 隔离的扁平原子 todo_* 工具（todos.json）
│   └── read_docs.py           # 限制在 cwd 内的 list_docs 与 read_docs（游标分页 + 预算截断 + 防路径穿越）
├── runtime/
│   ├── loop.py                # 无状态 4 步异步生成器、max_steps 收敛与协作式取消检查点
│   ├── tool_pipeline.py       # 4 阶段工具执行 Pipeline（取消/校验/权限与HITL/受控执行）与中断补齐原语
│   └── tracer.py              # Append-only traces.jsonl 写入与容错读取器
├── session/
│   ├── store.py               # 多会话 session.jsonl 持久化读写与只读会话/待办汇总
│   ├── context.py             # WindowContextBuilder 门面与向后兼容重导出
│   ├── tokens.py              # CJK/ASCII Token 估算与实测 usage 标定
│   ├── facts.py               # DeterministicFacts 确定性锚点与路径提取
│   ├── reminders.py           # <system-reminder> 组装器（记忆、待办、异常边界、滑动窗口降级）
│   ├── compaction.py          # 原子轮次切分、4 节增量结构化压缩与滑动窗口降级
│   └── memory.py              # LightweightMemoryManager 轻量记忆提取与关键词+时效性召回
├── harness.py                 # 有状态编排器（AgentHarness：上下文装配、驱动 loop、落盘、轮次间压缩与超窗强制恢复）
├── driver.py                  # 顶层流式运行入口（chat / run_chat / 极薄 TurnStream 取消句柄）
└── ui/
    ├── errors.py              # 可读错误、压缩分割线与工具结束行格式化原语
    ├── cli.py                 # 薄 async CLI 适配器（多会话命令、Ctrl+C 协作取消）
    ├── tui.py                 # 薄 Textual TUI 适配器（原生 async worker、会话切换、布局与绑定）
    └── tui_views.py           # 持久化会话状态重建与聊天/Inspector 视图渲染辅助
```

> 工具数据结构、`ToolDefinition` Schema 规范与多阶段工具执行 Pipeline 详见 [tools.md](tools.md)；Prefix-Cache-First 上下文压缩与持久化契约详见 [context-and-session.md](context-and-session.md)。

### 禁止导入边界

| 模块 | 允许依赖 | 严禁导入 |
|---|---|---|
| `config.py` / `types.py` | 标准库、`pydantic`、`pydantic-settings` | 任何上层业务模块 |
| `llm/` | `config.py`、`types.py`、`openai`（仅 `openai_adapter.py`） | `tools/`、`runtime/`、`session/`、`harness.py`、`driver.py`、`ui/` |
| `tools/` | `config.py`、`types.py` | `llm/`、`runtime/`、`session/`、`harness.py`、`driver.py`、`ui/` |
| `runtime/loop.py`、`tool_pipeline.py` | `types.py`、`llm/base.py`、`tools/base.py`、`tools/registry.py` | `openai`、`session/`、`runtime/tracer.py`、`harness.py`、`driver.py`、`ui/` |
| `runtime/tracer.py` | `types.py` | `llm/`、`tools/`、`session/`、`harness.py`、`driver.py`、`ui/` |
| `session/` | `config.py`、`types.py` | `llm/`、`tools/`、`runtime/`、`harness.py`、`driver.py`、`ui/` |
| `harness.py` | `config.py`、`types.py`、`llm/`、`tools/`、`runtime/`、`session/` | `driver.py`、`ui/` |
| `driver.py` | `harness.py`、`types.py` | `openai`、`llm/`、`tools/`、`runtime/`、`session/`、`ui/` |
| `ui/` | `driver.py`、`harness.py`、`config.py`、`types.py` | `openai`、`llm/`、`tools/`、`runtime/`、`session/` |

---

## 3. 核心数据契约（Python 3.13 + Pydantic v2）

所有数据契约定义在 [`src/smallest_agent/types.py`](../src/smallest_agent/types.py) 中，使用不可变模型（`ConfigDict(frozen=True)`）与 `Field(discriminator=...)` 联合类型，确保校验严谨及 `model_dump_json()` 无损序列化。

### 3.1 领域消息与工具契约

```python
class ToolCall(BaseModel, frozen=True):
    id: str
    name: str
    arguments: dict[str, Any] | None = None   # JSON 解析失败时为 None
    raw_arguments: str = ""                   # 保留原始 JSON 字符串，供回传/排障
    parse_error: str | None = None            # 参数解析异常描述，转交循环作为可恢复错误

class ToolResult(BaseModel, frozen=True):
    tool_call_id: str
    tool_name: str
    ok: bool
    output: str = ""                          # 失败或用户中断时强制为 ""
    error_code: ToolErrorCode | None = None   # 如 UNKNOWN_TOOL / INVALID_ARGUMENTS / PERMISSION_DENIED / INTERRUPTED
    error: str | None = None                  # 如 "用户中断" 或参数/执行错误
    hint: str | None = None                   # 自愈指引（合法值、前置工具等）
    interrupted: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)  # 确定性事实提取锚点（如 todo_id, doc_path）
    duration_ms: int = 0

class UserMessage(BaseModel, frozen=True):
    role: Literal["user"] = "user"
    content: str                              # 纯净用户输入，供 UI 聊天主区渲染
    reminders: list[str] = Field(default_factory=list)  # append-only 绑定的状态提醒
    timestamp: datetime = Field(default_factory=utc_now)

class AssistantMessage(BaseModel, frozen=True):
    role: Literal["assistant"] = "assistant"
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    interrupted: bool = False
    timestamp: datetime = Field(default_factory=utc_now)
    # 关键不变量：显式不包含 thought 字段，从类型层面杜绝历史思考过程泄漏进后续 Prompt

class ToolMessage(BaseModel, frozen=True):
    role: Literal["tool"] = "tool"
    tool_call_id: str
    tool_name: str
    output: str = ""
    ok: bool = True
    error_code: ToolErrorCode | None = None
    error: str | None = None
    hint: str | None = None
    interrupted: bool = False
    pruned: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)
```

**关键协议不变量**：
1. **`system_prompt` 独立且会话级冻结**：置于 `AgentContext` 与 `LLMRequest` 顶层，不混入 `messages`。创建会话时冻结写入 `SessionHeaderEntry.system_prompt`，全会话保持不可变；动态记忆与压缩摘要通过 `UserMessage.to_llm_content(compaction_block)` 附着于对应 `UserMessage`，最大化命中服务端 KV Prefix Cache。
2. **失败 `ToolMessage` 线协议映射**：通过 `ToolResult.to_llm_content(max_chars=...)` 统一出口序列化为 `role="tool"` 消息：若 `ok=True` 发送 `output`（超限时附带一次性截断提示）；若 `interrupted=True` 发送 `{"ok":false,"output":"","error":"用户中断"}`；其他失败发送紧凑 JSON `{"ok":false,"error_code":...,"error":...,"hint":...}`，保证下轮 LLM 明确感知失败原因与自愈方向。
3. **协议顺序校验器 `validate_protocol_sequence(messages)`**：任一含 `tool_calls=[c1..cn]` 的 `AssistantMessage` 之后，必须紧跟 `n` 条 `ToolMessage` 且 `tool_call_id` 按顺序一一配对；禁止存在悬空 `tool_call` 或孤立 `ToolMessage`。

### 3.2 运行时上下文、结果与取消句柄

```python
class ToolContext(BaseModel, frozen=True):
    session_id: str
    cwd: Path

class AgentContext(BaseModel, frozen=True):
    """由 harness.py::AgentHarness.prepare_turn_context 组装并传入无状态 loop.py 的只读运行时快照。"""
    turn_id: str
    system_prompt: str                        # 会话级冻结 system_prompt 快照
    history: list[Message]                    # append-only 历史消息（含生效压缩锚点）
    user_input: str
    user_reminders: list[str] = Field(default_factory=list)
    user_compaction_block: str = ""
    tool_context: ToolContext
    max_steps: int = 8
    model: str | None = None
    temperature: float | None = None
    request_timeout_s: float = 60.0
    tool_timeout_s: float = 30.0
```

- **`CancelToken`**：封装 `asyncio.Event`，提供 `cancel()`、`is_cancelled` 与 `async def wait()`，供 `loop.py` 在安全检查点协作响应中断。
- **`TurnStream` 与 `chat()`**（位于 `driver.py`）：由 `chat(harness, session_id, user_input)` 返回的极薄消费句柄，实现 `AsyncIterator[AgentEvent]`，暴露 `.cancel()` 与结束后的 `.result: TurnResult | None`，底层委托 `AgentHarness.execute_turn()` 执行。

---

## 4. 双层事件流契约

```text
Provider Raw Chunks
   ──[ProviderAdapter 窄口]──▶  AssistantEvent (4 种)
   ──[无状态 loop.py]─────────▶  AgentEvent (严格对称的生命周期树 + 流式增量)
   ──[harness.py]────────────▶  ① 写 traces.jsonl  ② 固化 SessionEntry  ③ yield 经 driver.py 给 CLI/TUI
```

### 4.1 Layer 1：`ProviderAdapter` 与 `AssistantEvent`

`ProviderAdapter` 接收包含 `tools: list[ToolDefinition]` 的 `LLMRequest`，仅暴露单一窄口方法：

```python
class ProviderAdapter(Protocol):
    def stream(self, req: LLMRequest) -> AsyncIterator[AssistantEvent]: ...
```

`AssistantEvent` 为 4 变体 discriminated union（`Field(discriminator="type")`）：
1. `ThinkingDelta(delta: str)`
2. `TextDelta(delta: str)`
3. `ToolCallDelta(index: int, call_id: str | None, name: str | None, arguments_delta: str)`
4. `AssistantDone(text: str, thought: str, tool_calls: list[ToolCall], finish_reason: Literal["stop", "tool_calls", "length"], usage: TokenUsage | None)` —— 由 Adapter 在本步结束时完成聚合输出，避免 `loop.py` 重复拼装片段。

传输异常通过 `ProviderError(code, message, retryable, partial)` 抛出：
- **首包前失败**（连接失败、首字超时、HTTP 429/5xx，未产出任何 `AssistantEvent`）：Adapter 内做可响应取消的指数退避重试，对上层透明。
- **流中失败**（已吐出 ≥1 个 delta 后断流或超时）：**绝不静默重试**（防止 UI 文本重复/错乱），直接抛出 `ProviderError(retryable=False, partial=True)` 交由 `loop.py` 优雅收敛为终态错误事件。
- **上下文超限**（HTTP 400/413/422 且匹配 `context_length_exceeded` 等模式）：归一化为 `ProviderError(code="CONTEXT_LENGTH_EXCEEDED", retryable=False, partial=False)`，由 `AgentHarness.execute_turn()` 触发强制结构化压缩恢复。

### 4.2 Layer 2：`run_loop()` 与对称的 `AgentEvent` 生命周期树

所有 `AgentEvent` 共享公共信封字段：`event_id: str`、`timestamp: datetime`、`turn_id: str`、`step: int`。

生命周期范围严格成对闭合（`Start` ↔ `End`）：

```text
TurnStartEvent(session_id, user_message, recalled_memories)       # 由 harness.py 发出
  ├── StepStartEvent(step)
  │     ├── AssistantStartEvent()
  │     │     ├── ThinkingDeltaEvent(delta)*                      # 瞬时流式片段
  │     │     ├── TextDeltaEvent(delta)*                          # 瞬时流式片段
  │     │     └── ToolCallDeltaEvent(index, call_id, name, ...)*  # 瞬时流式片段
  │     ├── AssistantEndEvent(message, thought, finish_reason, usage, duration_ms)
  │     ├── ToolStartEvent(call)                                  # 仅在实际开始执行时发出
  │     ├── ToolApprovalRequestedEvent / ToolApprovalResolvedEvent # 可选 HITL 门控事件
  │     ├── ToolEndEvent(call, result, duration_ms, skipped=False)
  │     └── ...（同一步的其余工具，默认顺序执行）
  └── StepEndEvent(step, outcome, duration_ms)                    # outcome: continue | completed | max_steps | interrupted | error
ContextCompactedEvent(mode, trigger, revision, ...)               # 触发压缩时由 harness.py 发出
TurnEndEvent(result: TurnResult, error: ErrorInfo | None)         # 唯一保证发出的终态事件
```

> **跳过工具的事件语义**：若同一步存在 `[tc1, tc2]` 且在 `tc1` 结束后或执行中被取消，未真正启动的 `tc2` **不发** `ToolStartEvent`，直接发出 `ToolEndEvent(call=tc2, result=ToolResult(..., ok=False, output="", error="用户中断", interrupted=True), duration_ms=0, skipped=True)`，既确保每个 `tool_call` 配对闭合，也不在 Trace 中伪造执行记录。

---

## 5. 协作式取消、流式边界与异常恢复

### 5.1 `<think>...</think>` 跨分片状态机（`llm/think_parser.py`）

- 2 状态流式解析器（`NORMAL` / `IN_THINK`）维护尾部前缀缓冲 `pending`：
  - `NORMAL` 态仅保留最长能匹配 `"<think>"` 前缀的末尾字符（≤ 6 字符）；普通 `<`（如 `"a < b"`）在下一字符到达时立刻作为正文吐出。
  - `IN_THINK` 态仅保留最长能匹配 `"</think>"` 前缀的末尾字符（≤ 7 字符）。
  - 流结束或中途被取消时调用 `flush()`，按当前所在状态将剩余缓冲全部吐出，保证零丢字。
- 原生 `delta.reasoning_content` 直接发射 `ThinkingDelta`，与 `delta.content` 经 `ThinkStreamParser` 的输出无缝并存，空增量不发射。

### 5.2 工具错误、最小异常边界与 `max_steps` 协议安全

- **多阶段工具执行 Pipeline（`runtime/tool_pipeline.py`，由 `runtime/loop.py` 调度）**：工具调用经过「Stage 0 调度前取消检查 → Stage 1 `ToolRegistry` 查表与强类型校验 → Stage 2 权限校验与 HITL 阻塞门控 → Stage 3 受控超时执行」四阶段流水线（详见 [tools.md](tools.md)）。其中任意阶段均可直接短路生成带 `error_code`/`error`/`hint` 的 `ToolResult` 并发出 `ToolEndEvent`，回喂给 LLM 自主纠错；权限策略抛错时 fail-closed 返回 `PERMISSION_DENIED`。
- **流迭代兜底**：`run_loop()` 中 `adapter.stream(req)` 的非预期异常统一归一化为 `ProviderError(code="INTERNAL_ERROR", ...)` 收敛退出（`asyncio.CancelledError` 除外）。
- **单步多工具默认顺序执行**：工具接口保留 `async`，`loop.py` 默认顺序调度，保证事件流确定性及单会话 `todos.json` 写安全。
- **`max_steps` 协议安全收敛**：`max_steps` 限制 LLM 推理步数（`1..max_steps`）。若第 `max_steps` 步 LLM 返回了 `tool_calls`，`loop.py` 会先执行完这批工具并生成配对 `ToolMessage`，再发出 `StepEndEvent(outcome="max_steps")` → `TurnEndEvent(status="max_steps")`，绝不发起第 `max_steps + 1` 次请求，也不留下悬空 `tool_call`。

### 5.3 纯协作式取消：统一收口在 `loop.py` 的 3 个安全检查点

取消操作通过 `TurnStream.cancel()` 触发 `CancelToken`，**完全在 `loop.py` 内部的安全检查点协作响应**，确保每次中断都正常走完 `StepEndEvent` → `TurnEndEvent` 生命周期闭环：

1. **检查点 1（Step 入口，调用 `adapter.stream()` 前）**
   - 若检测到取消，立即跳出循环，发出 `TurnEndEvent(status="interrupted")`。
2. **检查点 2（LLM 流式接收中，`AssistantDone` 前）**
   - 每个 `AssistantEvent` 前后竞争检测 `cancel.wait()`；一旦触发，立即关闭底层流，**丢弃尚未成形的半截 `tool_call` 碎片**（避免非法 JSON 破坏后续请求）。
   - 若已有部分输出文本，封装为 `AssistantMessage(content=partial, tool_calls=[], interrupted=True)`；否则保留空占位或直接收敛，依次发出 `AssistantEndEvent` → `StepEndEvent(outcome="interrupted")` → `TurnEndEvent(status="interrupted")`。
3. **检查点 3（工具调度与执行边界）**
   - 拿到 `AssistantEndEvent` 的完整 `tool_calls` 后，在每个工具启动前检查取消，并在等待工具执行期间竞争 `cancel.wait()`。
   - 一旦被中断，取消当前正在执行的工具任务并等待其清理退出，随后调用 `reconcile_interrupted_tool_calls(pending_calls, reason="用户中断")`（定义于 `runtime/tool_pipeline.py`，由 `runtime/loop.py` 重导出），按顺序为当前被中断的 `tool_call` 及后续所有未执行的 `tool_call` 构造配对的空结果：
     `ToolResult(tool_call_id=tc.id, tool_name=tc.name, ok=False, output="", error_code="INTERRUPTED", error="用户中断", interrupted=True)`
   - 依次发出 `ToolEndEvent`（未启动的工具 `skipped=True`）→ `StepEndEvent(outcome="interrupted")` → `TurnEndEvent(status="interrupted")`。

---

## 6. 持久化事实模型（`SessionEntry`）与 `AgentHarness` 编排

### 6.1 三类数据载体的职责区分

| 载体 | 性质与生命周期 | 存储文件 | 消费者 |
|---|---|---|---|
| **`AgentEvent`** | 瞬时内存流式事件 | 不落盘（仅内存中流转） | `AgentHarness` 据此驱动 Trace 与 Entry 固化，并经 `driver.py::TurnStream` 实时输出给 CLI/TUI |
| **`TraceRecord`** | 运行时诊断日志（含 `thought`、耗时、usage） | `<cwd>/.smallest-agent/sessions/<sid>/traces.jsonl` | 问题排查、TUI Inspector 面板（默认跳过逐 token delta，写入 `OSError` 静默降级） |
| **`SessionEntry`** | **最终持久化事实**（append-only 事件日志） | `<cwd>/.smallest-agent/sessions/<sid>/session.jsonl` | ① 重启后重建上下文窗口；② UI 按类型过滤展示对话历史 |

### 6.2 `SessionEntry` 联合类型

所有 `SessionEntry` 共享公共字段：`entry_id: str`、`timestamp: datetime`、`type: str`。

1. `SessionHeaderEntry(type="session_header", session_id, title, system_prompt, context_window_tokens, created_at)` — 会话元信息与冻结的 `system_prompt` 快照。
2. `MessageEntry(type="message", message: UserMessage | AssistantMessage | ToolMessage)` — 完整的单条消息事实（`UserMessage` 含持久化的 `reminders`，`AssistantMessage` 不含 `thought`）。
3. `CompactionEntry(type="compaction", mode, trigger, summary, deterministic_facts, first_kept_entry_id, compacted_count, compacted_turns, revision, tokens_before, tokens_after, fallback_reason)` — 上下文压缩事实：不删除旧 `SessionEntry`，仅记录摘要、确定性锚点与下次重建窗口的保留起点。

（人类可编辑的会话记忆 `MemoryItem` 独立存放在同级 `<cwd>/.smallest-agent/sessions/<sid>/memory.md`，不写入 `session.jsonl`。）

### 6.3 `AgentHarness` 持久化时机与并发保护

- `AgentHarness` 按 `session_id` 分配独立 `asyncio.Lock`（`execute_turn()` 持有直到轮次彻底收尾、异常或 `TurnStream.aclose()` 退出释放），保证同一 `session_id` 串行写入，不同会话并发隔离。
- **固化节奏**：
  - `TurnStartEvent`：立即将含 `reminders` 的 `MessageEntry(UserMessage)` 追加写入 `session.jsonl`（若为新会话先写入 `SessionHeaderEntry`）。
  - `StepEndEvent`（仅 `outcome != "error"`）：将本步已闭合的 `[AssistantMessage, *ToolMessages]` 作为 `MessageEntry` 批量追加写入 `session.jsonl`，保证磁盘上任何时刻的 `tool_call` 与 `tool_result` 都是完整配对的。
  - `TurnEndEvent`（完成时）：将新提取的用户偏好/事实原子追加写入 `memory.md`（`MemoryItem`）；若到达 `75%` 阈值则执行轮次间压缩并落盘 `CompactionEntry`、发出 `ContextCompactedEvent`。
  - 全程语义生命周期事件同步写入 `traces.jsonl`。

### 6.4 一份 `session.jsonl` 的双消费视角

1. **重启重建上下文窗口（`session/context.py` & `session/compaction.py`）**：
   - 顺序读取 `session.jsonl` 的全部 `SessionEntry`（跳过损坏行）；
   - 取 `SessionHeaderEntry.system_prompt` 作为不可变顶层系统提示词（旧版空快照回退至当前 `base_system_prompt`）；
   - 若存在 `CompactionEntry`，取最后一条并从 `first_kept_entry_id` 起收集保留消息，将 `CompactionEntry.render_block()` 注入锚定 `UserMessage` 顶部；保留区内所有 `MessageEntry` 维持 append-only 字节不变；
   - 通过 `session/reminders.py` 为当轮最新 `UserMessage` 生成 `reminders`（达到阈值从 `memory.md` 召回的 `MemoryItem`、Todo 变化/快照、异常边界、滑动窗口降级提醒），组装为只读 `AgentContext` 传入 `loop.py`。
2. **UI 历史展示（`ui/cli.py`、`ui/tui.py`、`ui/tui_views.py`）**：
   - 聊天主区通过 `get_chat_history()` 仅渲染纯净 `UserMessage.content`、`AssistantMessage.content` 与可选 `CompactionEntry` 压缩分割线；
   - `ToolMessage`、`UserMessage.reminders`、`memory.md`（`MemoryItem`）、`todos.json` 与 `traces.jsonl` 不污染主聊天流，由 `ui/tui_views.py` 重建到右侧 Inspector 面板按需查看。

---

## 7. 关键取舍与离线验证矩阵

### 核心取舍

1. **纯协作式取消检查点（`CancelToken`）替代强杀生成器的补救逻辑**：利用 `loop.py` 内部 3 个安全检查点保证所有中断均正常发出对称 `EndEvent` 闭环，`TurnStream` 逻辑单一清晰。
2. **Append-only `session.jsonl`（`SessionEntry`）替代全量覆写 `session.json`**：天然支持消息与压缩标记共存，重启可无损回溯，UI 与上下文重建共享同一份事实源且互不干扰；可编辑记忆 `memory.md` 与 `todos.json` 各自独立原子落盘。
3. **Prefix-Cache-First 策略替代动态 `system_prompt` 槽位与事后裁剪**：冻结顶层 `system_prompt` 并将记忆/状态提醒附着到当轮 `UserMessage.reminders`，既最大化 KV Cache 命中率，又保持抗压缩语义与 UI 双视图隔离。
4. **单步多工具默认顺序执行（接口保留 `async`）**：换取确定性事件顺序与 `todos.json` 写安全；未来若对纯只读工具引入并发，无需修改工具协议或上层契约。

### 离线验证矩阵（`uv run pytest`，零真实 API Key 依赖）

| 验证维度 | 核心测试场景 |
|---|---|
| **流式解析** | `ThinkStreamParser` 单字符/随机分片切分 `<think>...</think>`、伪 `<`（`a < b`）、未闭合 `<think>` `flush()` 与 `reasoning_content` 混合输出 |
| **核心循环** | 4 步循环正常问答；工具参数畸形 JSON / 校验失败 / 运行时异常转 `ToolResult(ok=False)` 后 LLM 自恢复；`max_steps` 步返回 `tool_calls` 时先配对执行再收敛退出 |
| **协作式中断** | Step 入口中断；LLM 流式中途中断（丢弃半截 `tool_call`）；单步 `[tc1, tc2, tc3]` 执行到 `tc2` 时中断（`tc1` 正常、`tc2`/`tc3` 配对空结果 `"用户中断"` 且 `tc3` 为 `skipped=True`）；携带中断历史续聊 |
| **前缀缓存与压缩** | 冻结 `system_prompt`、append-only `MessageEntry`、轮次间 75% 4 节增量压缩（`A -> B`）、`DeterministicFacts`、50% `sliding_window` 降级、`CONTEXT_LENGTH_EXCEEDED` 强制压缩恢复 |
| **鲁棒性与 UI** | 坏 JSONL 行/坏会话跳过、非关键钩子降级、持久化失败锁释放、TUI 多会话状态重建与可读中文错误格式化 |
