# Agent Loop、Provider Adapter 与 Harness 架构设计

> Verified against: `main@8110e01` (2026-12-16)

## 1. 架构概述与核心设计原则

- **无状态 Agent Loop（`runtime/loop.py`）**：核心循环实现为无状态异步生成器（`AsyncIterator[AgentEvent]`），仅接收外部组装好的只读 `AgentContext`、窄口 `ProviderAdapter`、工具注册表 `ToolRegistry` 与协作式 `CancelToken`。`loop.py` 不持有会话状态，不执行任何磁盘 I/O。
- **有状态编排层（`harness.py`）**：作为 CLI、TUI 与集成测试的唯一运行时入口，负责按 `session_id` 组装上下文（读取 `SessionEntry` 重建窗口、裁剪历史、召回记忆并注入固定槽位）、驱动 `loop.py`、将瞬时事件转发给前端，同时在内部统一收口 `traces.jsonl` 记录与 `session.jsonl` 持久化。
- **窄口 Provider Adapter（`llm/`）**：屏蔽不同 LLM Provider 的流式差异，将原始流式分片翻译为统一的助手事件流 `AssistantEvent`；`loop.py` 进一步将 `AssistantEvent` 与工具执行生命周期封装为对称的运行时事件流 `AgentEvent`。
- **瞬时事件与持久化事实分离**：`AgentEvent` 仅在内存中流转，驱动实时 UI 与过程追踪；最终持久化事实统一封装为 append-only 的 `SessionEntry` 写入 `session.jsonl`，重启时据此重建上下文窗口并支持前端按 `entry.type` 过滤渲染。

---

## 2. 分层架构与模块边界

强制执行 5 层严格单向无环依赖（下层绝不反向 import 上层）：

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

### 目录规划

```text
src/smallest_agent/
├── config.py                  # Pydantic 运行时与环境变量配置（.env）
├── types.py                   # 领域消息、事件联合类型、SessionEntry、上下文与协议校验器
├── llm/
│   ├── base.py                # ProviderAdapter Protocol 与 ProviderError
│   ├── think_parser.py        # 流式 <think>...</think> 状态机（兼容原生 reasoning_content）
│   ├── openai_adapter.py      # 薄封装 AsyncOpenAI 流式传输、首包前重试与 tool_calls 聚合
│   └── fake_adapter.py        # 确定性脚本化 Adapter，支撑离线单测与无 Key 演示
├── tools/
│   ├── base.py                # ToolDefinition、ToolPromptSpec、AgentTool、ToolContext(session_id, cwd) 与 ToolExecutionOutput/Error
│   ├── registry.py            # 工具注册、静态扁平 Schema 守卫、ToolDefinition 导出与参数校验原语
│   ├── calculator.py          # 安全 AST 数学表达式求值（禁用 eval）
│   ├── search.py              # Mock 异步搜索工具
│   ├── weather.py             # Mock 异步天气工具
│   ├── todo.py                # 按 session_id + cwd 隔离的扁平原子 todo_* 工具（todos.json）
│   └── read_docs.py           # 限制在 cwd 内的 list_docs 与 read_docs（防路径穿越）
├── runtime/
│   ├── loop.py                # 无状态 4 步异步生成器、多阶段工具执行 Pipeline（校验→权限/HITL→执行）与取消收口
│   └── tracer.py              # Append-only traces.jsonl 写入器
├── session/
│   ├── store.py               # 多会话 session.jsonl 持久化读写与会话管理
│   ├── context.py             # 基于 SessionEntry 重建上下文窗口、ToolResult 裁剪与压缩
│   └── memory.py              # 轻量记忆提取、召回与固定槽位格式化
├── harness.py                 # 唯一有状态编排入口：AgentHarness / TurnStream
└── ui/
    ├── cli.py                 # 薄 async CLI 适配器（多会话命令、Ctrl+C 协作取消）
    └── tui.py                 # 薄 Textual TUI 适配器（原生 async worker、会话切换、检查器）
```

> 工具数据结构、`ToolDefinition` Schema 规范与多阶段工具执行 Pipeline 详见 [tools.md](file:///c:/Users/Lenovo/Desktop/a-smallest-agent/docs/design/tools.md)。

### 禁止导入边界

| 模块 | 允许依赖 | 严禁导入 |
|---|---|---|
| `config.py` / `types.py` | 标准库、`pydantic`、`pydantic-settings` | 任何上层业务模块 |
| `llm/` | `config.py`、`types.py`、`openai`（仅 `openai_adapter.py`） | `tools/`、`runtime/`、`session/`、`harness.py`、`ui/` |
| `tools/` | `config.py`、`types.py` | `llm/`、`runtime/`、`session/`、`harness.py`、`ui/` |
| `runtime/loop.py` | `types.py`、`llm/base.py`、`tools/registry.py` | `openai`、`session/`、`runtime/tracer.py`、`harness.py`、`ui/` |
| `session/` | `config.py`、`types.py` | `llm/`、`tools/`、`runtime/`、`harness.py`、`ui/` |
| `harness.py` | `config.py`、`types.py`、`llm/`、`tools/`、`runtime/`、`session/` | `ui/` |
| `ui/` | `harness.py`、`config.py`、`types.py` | `openai`、`runtime/loop.py`、`session/store.py` |

---

## 3. 核心数据契约（Python 3.13 + Pydantic v2）

所有数据契约定义在 `types.py` 中，使用不可变模型（`ConfigDict(frozen=True)`）与 `Field(discriminator=...)` 联合类型，确保校验严谨及 `model_dump_json()` 无损序列化。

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
    error_code: str | None = None             # 如 UNKNOWN_TOOL / INVALID_ARGUMENTS / PERMISSION_DENIED / INTERRUPTED
    error: str | None = None                  # 如 "用户中断" 或参数/执行错误
    hint: str | None = None                   # 自愈指引（合法值、前置工具等）
    interrupted: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)  # 轻量裁剪锚点（如 todo_id, doc_path）
    duration_ms: int = 0

class UserMessage(BaseModel, frozen=True):
    role: Literal["user"] = "user"
    content: str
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
    error: str | None = None
    interrupted: bool = False
    pruned: bool = False                      # 仅用于内存上下文裁剪视图，不落盘
    timestamp: datetime = Field(default_factory=utc_now)

Message = Annotated[
    UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]
```

**关键协议不变量**：
1. **`system_prompt` 独立字段**：置于 `AgentContext` 与 `LLMRequest` 顶层，不混入 `messages`。既屏蔽 OpenAI（`messages[0]`）与其他 Provider（顶层 `system`）的协议差异，也从结构上保证 `System Prompt → ## Memory 固定槽位 → ## Conversation Summary` 永远不会被滑动窗口裁掉。
2. **失败 `ToolMessage` 线协议映射**：通过 `ToolResult.to_llm_content()` 统一出口序列化为 `role="tool"` 消息：若 `ok=True` 发送 `output`；若 `interrupted=True` 发送 `{"ok": false, "output": "", "error": "用户中断"}`；其他失败发送 `{"ok": false, "error_code": "...", "error": "...", "hint": "..."}`，保证下轮 LLM 明确感知失败原因与自愈方向。
3. **协议顺序校验器 `validate_protocol_sequence(messages)`**：任一含 `tool_calls=[c1..cn]` 的 `AssistantMessage` 之后，必须紧跟 `n` 条 `ToolMessage` 且 `tool_call_id` 按顺序一一配对；禁止存在悬空 `tool_call` 或孤立 `ToolMessage`。

### 3.2 运行时上下文、结果与取消句柄

```python
class ToolContext(BaseModel, frozen=True):
    session_id: str
    cwd: Path

class AgentContext(BaseModel, frozen=True):
    """由 harness.py 组装并传入无状态 loop.py 的只读运行时快照。"""
    turn_id: str
    system_prompt: str                        # Base System + 固定 Memory 槽位 + 可选 Summary
    history: list[Message]                    # 已裁剪且通过协议校验的历史消息
    user_input: str
    tool_context: ToolContext
    max_steps: int = 8
    model: str | None = None
    temperature: float | None = None
    request_timeout_s: float = 60.0
    tool_timeout_s: float = 30.0

TurnStatus = Literal["completed", "max_steps", "interrupted", "error"]

class TurnResult(BaseModel, frozen=True):
    turn_id: str
    session_id: str
    status: TurnStatus
    final_answer: str = ""
    steps_executed: int = 0
    new_messages: list[Message] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error: ErrorInfo | None = None
```

- **`CancelToken`**：封装 `asyncio.Event`，提供 `cancel()`、`is_cancelled` 与 `async def wait()`，供 `loop.py` 在安全检查点协作响应中断。
- **`TurnStream`**：由 `AgentHarness.stream_turn()` 返回的消费句柄，实现 `AsyncIterator[AgentEvent]`，同时暴露 `.cancel()` 与结束后的 `.result: TurnResult | None`。

---

## 4. 双层事件流契约

```text
Provider Raw Chunks
   ──[ProviderAdapter 窄口]──▶  AssistantEvent (4 种)
   ──[无状态 loop.py]─────────▶  AgentEvent (严格对称的生命周期树 + 流式增量)
   ──[harness.py]─────────────▶  ① 实时 yield 给 CLI/TUI  ② 写 traces.jsonl  ③ 固化 SessionEntry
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
  │     ├── ToolEndEvent(call, result, duration_ms, skipped=False)
  │     └── ...（同一步的其余工具，默认顺序执行）
  └── StepEndEvent(step, outcome, duration_ms)                    # outcome: continue | completed | max_steps | interrupted | error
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

### 5.2 工具错误与 `max_steps` 协议安全

- **多阶段工具执行 Pipeline（归属 `runtime/loop.py`）**：工具调用经过「Stage 0 调度前取消检查 → Stage 1 `ToolRegistry` 查表与强类型校验 → Stage 2 权限校验与 HITL 阻塞门控 → Stage 3 受控超时执行」四阶段流水线（详见 [tools.md](file:///c:/Users/Lenovo/Desktop/a-smallest-agent/docs/design/tools.md)）。其中任意阶段均可直接短路生成带 `error_code`/`error`/`hint` 的 `ToolResult` 并发出 `ToolEndEvent`，回喂给 LLM 自主纠错。
- **单步多工具默认顺序执行**：工具接口保留 `async`，`loop.py` 默认顺序调度，保证事件流确定性及单会话 `todos.json` 写安全。
- **`max_steps` 协议安全收敛**：`max_steps` 限制 LLM 推理步数（`1..max_steps`）。若第 `max_steps` 步 LLM 返回了 `tool_calls`，`loop.py` 会先执行完这批工具并生成配对 `ToolMessage`，再发出 `StepEndEvent(outcome="max_steps")` → `TurnEndEvent(status="max_steps")`，绝不发起第 `max_steps + 1` 次请求，也不留下悬空 `tool_call`。

### 5.3 纯协作式取消：统一收口在 `loop.py` 的 3 个安全检查点

取消操作通过 `TurnStream.cancel()` 触发 `CancelToken`，**完全在 `loop.py` 内部的安全检查点协作响应**，确保每次中断都正常走完 `StepEndEvent` → `TurnEndEvent` 生命周期闭环。因此 `harness.py` 仅需一套常规消费与持久化路径，无需额外的硬取消补救层：

1. **检查点 1（Step 入口，调用 `adapter.stream()` 前）**
   - 若检测到取消，立即跳出循环，发出 `TurnEndEvent(status="interrupted")`。
2. **检查点 2（LLM 流式接收中，`AssistantDone` 前）**
   - 每个 `AssistantEvent` 前后竞争检测 `cancel.wait()`；一旦触发，立即关闭底层流，**丢弃尚未成形的半截 `tool_call` 碎片**（避免非法 JSON 破坏后续请求）。
   - 若已有部分输出文本，封装为 `AssistantMessage(content=partial, tool_calls=[], interrupted=True)`；否则保留空占位或直接收敛，依次发出 `AssistantEndEvent` → `StepEndEvent(outcome="interrupted")` → `TurnEndEvent(status="interrupted")`。
3. **检查点 3（工具调度与执行边界）**
   - 拿到 `AssistantEndEvent` 的完整 `tool_calls` 后，在每个工具启动前检查取消，并在等待工具执行期间竞争 `cancel.wait()`。
   - 一旦被中断，取消当前正在执行的工具任务并等待其清理退出，随后调用纯函数 `reconcile_interrupted_tool_calls(pending_calls, reason="用户中断")`，按顺序为当前被中断的 `tool_call` 及后续所有未执行的 `tool_call` 构造配对的空结果：
     `ToolResult(tool_call_id=tc.id, tool_name=tc.name, ok=False, output="", error="用户中断", interrupted=True)`
   - 依次发出 `ToolEndEvent`（未启动的工具 `skipped=True`）→ `StepEndEvent(outcome="interrupted")` → `TurnEndEvent(status="interrupted")`。

---

## 6. 持久化事实模型（`SessionEntry`）与 `harness.py` 编排

### 6.1 三类数据载体的职责区分

| 载体 | 性质与生命周期 | 存储文件 | 消费者 |
|---|---|---|---|
| **`AgentEvent`** | 瞬时内存流式事件 | 不落盘（仅内存中流转） | CLI/TUI 实时渲染；`harness.py` 据此驱动 Trace 与 Entry 固化 |
| **`TraceRecord`** | 运行时诊断日志（含 `thought`、耗时、usage） | `<cwd>/.smallest-agent/sessions/<sid>/traces.jsonl` | 问题排查、TUI Inspector 面板（默认跳过逐 token delta，可配置开启） |
| **`SessionEntry`** | **最终持久化事实**（append-only 事件日志） | `<cwd>/.smallest-agent/sessions/<sid>/session.jsonl` | ① 重启后重建上下文窗口；② UI 按类型过滤展示对话历史 |

### 6.2 `SessionEntry` 联合类型

所有 `SessionEntry` 共享公共字段：`entry_id: str`、`timestamp: datetime`、`type: str`。

1. `SessionHeaderEntry(type="session_header", session_id: str, title: str, created_at: datetime)` — 会话元信息首行。
2. `MessageEntry(type="message", message: UserMessage | AssistantMessage | ToolMessage)` — 完整的单条消息事实（`AssistantMessage` 不含 `thought`）。
3. `CompactionEntry(type="compaction", summary: str, first_kept_entry_id: str, compacted_count: int)` — 上下文压缩事实：不删除旧 `SessionEntry`，仅记录摘要与下次重建窗口的保留起点。
4. `MemoryEntry(type="memory", content: str, source: str)` — 轻量记忆事实（保留来源与时间戳）。

### 6.3 `harness.py` 持久化时机与并发保护

- `AgentHarness` 持有 per-session `asyncio.Lock`，保证同一 `session_id` 的写入串行化，同时允许多个独立会话（如窗口 1 与窗口 2）并发执行且状态完全隔离。
- **固化节奏**：
  - `TurnStartEvent`：立即将用户输入的 `MessageEntry(UserMessage)` 追加写入 `session.jsonl`（若为新会话先写入 `SessionHeaderEntry`）。
  - `StepEndEvent`：将本步已闭合的 `[AssistantMessage, *ToolMessages]` 作为 `MessageEntry` 批量追加写入 `session.jsonl`，保证磁盘上任何时刻的 `tool_call` 与 `tool_result` 都是完整配对的。
  - `TurnEndEvent`（或下轮组装上下文前）：若触发压缩阈值，追加 `CompactionEntry`；若有新提取的轻量记忆，追加 `MemoryEntry`。
  - 全程所有语义生命周期事件同步写入并 `flush` 到 `traces.jsonl`。

### 6.4 一份 `session.jsonl` 的双消费视角

1. **重启重建上下文窗口（`session/context.py`）**：
   - 顺序读取 `session.jsonl` 的全部 `SessionEntry`；
   - 若存在 `CompactionEntry`，取**最后一条**的 `summary`，并从 `first_kept_entry_id` 起向后收集所有 `MessageEntry`（若无压缩记录则取全部 `MessageEntry`）；
   - 按轮次对齐检查协议完整性（`validate_protocol_sequence`），对较早轮次的 `ToolMessage` 执行正文裁剪（保留 `tool_call_id`、`tool_name`、`ok`/`error` 与 todo ID / 文档路径等关键锚点，截断冗长正文）；
   - 召回 `MemoryEntry` 填入 `System Prompt` 后的固定 `## Memory` 槽位（再接可选 `## Conversation Summary`），组装为只读 `AgentContext` 传入 `loop.py`。
2. **UI 历史展示（`ui/cli.py`, `ui/tui.py`）**：
   - 聊天主区只需按类型过滤：`entry.type == "message"` 且 `entry.message.role in ("user", "assistant")`（可选在 `CompactionEntry` 处展示一条折叠分隔提示）；
   - `ToolMessage`、`CompactionEntry`、`MemoryEntry` 与 `traces.jsonl` 不污染主聊天流，仅在右侧 Inspector 面板按需查看。

---

## 7. 关键取舍与离线验证矩阵

### 核心取舍

1. **纯协作式取消检查点（`CancelToken`）替代强杀生成器的补救逻辑**：利用 `loop.py` 内部 3 个安全检查点保证所有中断均正常发出对称 `EndEvent` 闭环，`harness.py` 逻辑单一清晰。
2. **Append-only `session.jsonl`（`SessionEntry`）替代全量覆写 `session.json`**：天然支持消息、压缩标记与记忆事实共存，重启可无损回溯，UI 与上下文重建共享同一份事实源且互不干扰。
3. **单步多工具默认顺序执行（接口保留 `async`）**：换取确定性事件顺序与 `todos.json` 写安全；未来若对纯只读工具引入并发，无需修改工具协议或上层契约。
4. **`system_prompt` 独立字段 + `AssistantMessage` 移除 `thought`**：从类型层面防止思考过程泄漏与压缩误删固定槽位记忆。

### 离线验证矩阵（`uv run pytest`，零真实 API Key 依赖）

| 验证维度 | 核心测试场景 |
|---|---|
| **流式解析** | `ThinkStreamParser` 单字符/随机分片切分 `<think>...</think>`、伪 `<`（`a < b`）、未闭合 `<think>` `flush()` 与 `reasoning_content` 混合输出 |
| **核心循环** | 4 步循环正常问答；工具参数畸形 JSON / 校验失败 / 运行时异常转 `ToolResult(ok=False)` 后 LLM 自恢复；`max_steps` 步返回 `tool_calls` 时先配对执行再收敛退出 |
| **协作式中断** | Step 入口中断；LLM 流式中途中断（丢弃半截 `tool_call`）；单步 `[tc1, tc2, tc3]` 执行到 `tc2` 时中断（`tc1` 正常、`tc2`/`tc3` 配对空结果 `"用户中断"` 且 `tc3` 为 `skipped=True`）；携带中断历史续聊 |
| **持久化与重建** | `SessionEntry` 写入与重启重建上下文窗口；`CompactionEntry` 触发后固定 `## Memory` 槽位不变、历史 `ToolMessage` 保留锚点且通过 `validate_protocol_sequence`；UI 过滤仅渲染 user/assistant |
| **多会话隔离** | 窗口 1 与窗口 2 并发执行，`session.jsonl`、`todos.json`、`traces.jsonl` 严格按 `session_id` 隔离，零串扰 |
