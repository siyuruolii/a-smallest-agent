# 工具子系统与执行 Pipeline 设计

> Verified against: `main@49affed` + flat module layout (2026-12-16)

## 1. 设计原则与边界划分

工具子系统由**数据结构与边界隔离**和 **Prompt Engineering 规范**两部分构成：

- **职责分离**：
  - `tools/` 负责纯声明式 `ToolDefinition`、可执行 `AgentTool`、`ToolRegistry`（注册期静态 Schema 守卫、目录导出与强类型参数校验原语）以及各业务工具的纯业务逻辑。
  - **多阶段工具执行 Pipeline 位于 `runtime/tool_pipeline.py`，由 `runtime/loop.py` 调度**（见第 4 节；`runtime/loop.py` 与 `runtime/__init__.py` 重导出核心策略与中断补齐接口）：一个 `tool_call` 从调度前取消检查、查表与参数校验、权限校验与 HITL 阻塞门控，到受控执行与超时收口，任意阶段均可直接短路产出标准 `ToolResult` 并发出 `ToolEndEvent`。
- **Prompt Engineering 作为一等契约**：参数强类型且扁平（严禁嵌套对象）、强制五段式结构化描述（何时用 / 何时不用 / 边界 / few-shot）、可自愈的结构化错误信息（`error_code` + `error` + `hint`）。

---

## 2. 四个核心数据结构

```text
AgentTool (可执行单元：prompt_spec + args_model + async execute)
   ├── 编译 ──▶ ToolDefinition (发给 LLM 的纯声明契约)
   └── 注册 ──▶ ToolRegistry (注册期静态守卫、目录导出、参数校验原语)
                   └── 由 runtime/tool_pipeline.py + runtime/loop.py 执行 ──▶ ToolResult
```

### 2.1 `ToolDefinition`（纯声明式契约）

作为 `LLMRequest.tools: list[ToolDefinition]` 传给 `ProviderAdapter`，不包含任何执行逻辑：

```python
class ToolDefinition(BaseModel, frozen=True):
    name: str                                # 强约束正则: ^[a-z][a-z0-9_]{1,63}$
    description: str                         # 由 ToolPromptSpec.render() 编译生成
    input_schema: dict[str, Any]             # 经净化与扁平化检查的 JSON Schema (type="object", additionalProperties=False)
    read_only: bool = True                   # 只读/写状态标记，供审计、权限策略与 UI 展示
    timeout_s: float | None = None           # 单工具超时覆盖；为 None 时回退到全局 tool_timeout_s
```

### 2.2 `ToolPromptSpec` 与 `AgentTool`（可执行工具单元）

将业务逻辑与 `tool_call_id`、计时、权限门控和异常捕获解耦——工具实现只需关注强类型输入与纯业务输出：

```python
class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=False)  # 拒绝模型幻觉出的未知参数

class ToolPromptSpec(BaseModel, frozen=True):
    summary: str
    when_to_use: list[str]
    when_not_to_use: list[str]
    boundaries: list[str]
    examples: list[tuple[str, dict[str, Any]]]

    def render(self) -> str: ...

class ToolExecutionOutput(BaseModel, frozen=True):
    output: str
    metadata: dict[str, Any] = Field(default_factory=dict)   # 轻量锚点（如 todo_id, doc_path, line_range, next_cursor）

class ToolExecutionError(Exception):
    def __init__(self, code: ToolErrorCode, message: str, hint: str | None = None) -> None: ...

class AgentTool(ABC, Generic[ArgsT]):
    name: str
    prompt_spec: ToolPromptSpec
    args_model: type[ArgsT]
    read_only: bool = True
    timeout_s: float | None = None

    def definition(self) -> ToolDefinition: ...

    @abstractmethod
    async def execute(self, args: ArgsT, ctx: ToolContext) -> ToolExecutionOutput: ...
```

### 2.3 `ToolResult`（统一返回契约与自愈错误载体）

```python
ToolErrorCode = Literal[
    "UNKNOWN_TOOL",
    "INVALID_JSON",
    "INVALID_ARGUMENTS",
    "PERMISSION_DENIED",
    "USER_REJECTED",
    "NOT_FOUND",
    "ACCESS_DENIED",
    "TIMEOUT",
    "EXECUTION_ERROR",
    "INTERRUPTED",
]

class ToolResult(BaseModel, frozen=True):
    tool_call_id: str
    tool_name: str
    ok: bool
    output: str = ""                         # 失败或用户中断时强制为 ""
    error_code: ToolErrorCode | None = None
    error: str | None = None                 # 发生了什么（用户中断时固定为 "用户中断"）
    hint: str | None = None                  # 自愈指引：如何修正参数、合法值、或应先调哪个工具
    interrupted: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)  # 供 session/facts.py 与 session/memory.py 提取确定性锚点
    duration_ms: int = 0

    def to_llm_content(self, max_chars: int | None = None) -> str:
        """ProviderAdapter 序列化为 role='tool' 时的单一出口（含一次性线协议长度兜底）。"""
        ...
```

**`to_llm_content(max_chars=...)` 序列化规则**：
- `interrupted=True`：固定返回 `{"ok":false,"output":"","error":"用户中断"}`。
- `ok=True`：若未超 `max_chars` 直接返回 `output`；若超出则一次性截取前缀并附带尾部提示（存在 `metadata["next_cursor"]` 时输出 `continue with cursor=...`，否则输出 `narrow query parameters if needed`）。该截断在工具消息首次进入线协议时确定性生效，不随轮次推进事后改写历史 `ToolMessage`。
- 其他失败：返回紧凑 JSON `{"ok":false,"error_code":...,"error":...,"hint":...}`，让 LLM 直接读取错误原因与自愈建议。

### 2.4 `ToolRegistry`（注册期守门与校验原语）

`ToolRegistry` 仅负责工具目录管理与静态/参数校验原语，**不持有**取消、权限、HITL 或事件流调度逻辑：

- `register(tool: AgentTool) -> None`：
  1. 校验 `tool.name` 符合 `^[a-z][a-z0-9_]{1,63}$` 且不重名；
  2. 执行**注册期静态扁平 Schema 守卫**（见 3.2），不符合规范直接 Fail-Fast 报错。
- `definitions() -> list[ToolDefinition]`：按注册顺序导出只读 `ToolDefinition` 列表。
- `get(name: str) -> AgentTool | None`：按名查找工具。
- `validate_call(tool: AgentTool, call: ToolCall) -> tuple[ToolArgs | None, ToolResult | None]`：
  - 若 `call.parse_error` 非空，返回 `INVALID_JSON` 自愈 `ToolResult`；
  - 否则执行 `tool.args_model.model_validate(call.arguments or {})`，失败时清洗 `ValidationError` 并返回 `INVALID_ARGUMENTS` 自愈 `ToolResult`。

---

## 3. Tool Schema 的 Prompt Engineering 规范

### 3.1 五段式 `ToolPromptSpec` 渲染模板

每个工具强制提供 `ToolPromptSpec`，`render()` 统一输出高信噪比 `description`：

```text
<summary: 一句话说清核心能力>

When to use:
- <明确适用场景>

When NOT to use:
- <明确禁用场景 & 与其他工具的分工边界>

Boundaries & constraints:
- <安全边界 / Mock 数据范围 / 截断与分页规则>

Examples:
- <场景描述> -> {"arg1": "...", "arg2": ...}
```

### 3.2 强类型扁平参数守卫（Registration-Time Static Guard）

`ToolRegistry.register()` 编译 `input_schema` 时强制执行以下守卫与净化规则：

1. **零嵌套约束**：禁止出现 `$defs` / `$ref`、嵌套 `type == "object"` 属性、以及未约束类型的自由 `dict`；仅允许顶层标量（`str | int | float | bool`）、`Literal[...]` 枚举或简单标量列表（`list[str]` 等）。
2. **字段描述完备性**：`args_model` 的每个字段必须带有非空 `Field(description="...")` 说明格式、单位或取值语义；`ToolPromptSpec` 的 `summary`、`when_to_use`、`when_not_to_use`、`boundaries`、`examples` 均不能为空。
3. **Schema 净化器**：剥离 Pydantic v2 生成的冗余 `title`，将 `T | None`（`anyOf`）简化为对各类 OpenAI-compatible 网关友好的基础类型 + 可选说明，并显式写入 `additionalProperties: false`。

### 3.3 `ValidationError` 自愈清洗规则

当 `model_validate()` 失败时，清洗器剥离 Pydantic 官方文档链接等噪音，按字段生成精确的自愈信息：

- **缺少必填字段**：指明缺失字段名与期望类型；
- **多余未知字段**（`extra="forbid"` 触发）：指出非法参数名，并列出该工具全部合法参数名；
- **类型/范围/枚举错误**：对 `Literal` 列出全部允许枚举值，对 `ge`/`le`/`min_length` 给出合法范围。

---

## 4. `runtime/tool_pipeline.py` 与 `runtime/loop.py` 工具执行 Pipeline

工具执行的完整流水线封装在 [`src/smallest_agent/runtime/tool_pipeline.py`](../src/smallest_agent/runtime/tool_pipeline.py) 并由 [`src/smallest_agent/runtime/loop.py`](../src/smallest_agent/runtime/loop.py) 调度，确保取消、校验、权限/HITL 阻塞与执行都在同一条协作式状态路径上收口，且**任意阶段均可直接短路**生成规范 `ToolResult` 并发出 `ToolEndEvent`。

```text
tool_call
  │
  ▼ [Stage 0: 调度前取消检查]
  ├─ 已取消 ──────────────────▶ ToolEndEvent(INTERRUPTED, "用户中断", skipped=True)
  │
  ▼ ToolStartEvent(call)
  │
  ▼ [Stage 1: 查表与强类型参数校验] (ToolRegistry.get + validate_call)
  ├─ 未知工具 / JSON畸形 / 参数校验失败 ──▶ ToolEndEvent(UNKNOWN_TOOL / INVALID_JSON / INVALID_ARGUMENTS)
  │
  ▼ [Stage 2: 权限校验与 HITL 阻塞门控] (ToolPermissionPolicy / ToolApprovalGate)
  ├─ 策略抛错 / DENY ─────────▶ ToolEndEvent(PERMISSION_DENIED)
  ├─ ASK (等待人工确认 vs CancelToken):
  │    ├─ 取消 ───────────────▶ ToolEndEvent(INTERRUPTED, "用户中断")
  │    ├─ 拒绝 ───────────────▶ ToolEndEvent(USER_REJECTED, hint="尊重用户拒绝，勿重复强行调用")
  │    └─ 批准 ───────────────┐
  ├─ ALLOW ───────────────────┘
  │
  ▼ [Stage 3: 受控执行与超时/中断收口] (asyncio.wait_for + CancelToken 竞争)
  ├─ 取消 ────────────────────▶ 取消并等待任务清理 ─▶ ToolEndEvent(INTERRUPTED, "用户中断")
  ├─ 超时 / ToolExecutionError / 兜底异常 ──▶ ToolEndEvent(TIMEOUT / 业务错误码 / EXECUTION_ERROR)
  └─ 成功 ────────────────────▶ ToolEndEvent(ok=True, output, metadata, duration_ms)
```

### 各阶段契约要点

- **Stage 0（调度前取消检查）**：单步存在多个 `tool_calls` 时，若前面已触发 `CancelToken`，后续尚未启动的工具直接跳过 `ToolStartEvent`，发出 `ToolEndEvent(..., skipped=True)`，并在结果中写入 `error_code="INTERRUPTED"`、`error="用户中断"`、`output=""`。
- **Stage 1（查表与强类型参数校验）**：发出 `ToolStartEvent(call)` 后再做查表与校验，使 Trace 面板清晰记录模型幻觉出的坏调用及其自愈错误。
- **Stage 2（权限校验与 HITL 阻塞）**：通过可插拔的 `ToolPermissionPolicy` 与 `ToolApprovalGate` 注入（默认 `AllowAllPermissionPolicy` 零阻塞，可按 `read_only=False` 开启人工确认）。当 `policy.check()` 抛异常时 fail-closed 收敛为 `PERMISSION_DENIED`；策略返回 `ASK` 时发出 `ToolApprovalRequestedEvent` / `ToolApprovalResolvedEvent` 并在等待期间竞争 `CancelToken`。
- **Stage 3（受控执行）**：竞争 `asyncio.wait_for(tool.execute(args, ctx), timeout)` 与 `CancelToken`；绝不吞掉非预期的外层 `asyncio.CancelledError`，而协作取消信号触发时先取消内部工具任务并等待清理，再产出 `"用户中断"` `ToolResult`。
- **协议不变量**：无论哪一阶段短路退出，最终都产出唯一配对的 `ToolResult` 与 `ToolEndEvent`，并由 `loop.py` 封装为 `ToolMessage` 写入本步消息流，保证 `AssistantMessage.tool_calls` 与 `ToolMessage` 100% 1:1 闭合。

---

## 5. 内置业务工具清单（共 9 个扁平原子工具）

将 `todo` 拆分为 4 个零条件必填字段的原子工具，并为 `list_docs` / `read_docs` 提供游标分页与字符预算截断：

| 工具名 | `read_only` | 扁平强类型参数 | 核心边界（何时用 / 何时不用） | 典型自愈错误（`error_code` + `hint`） |
|---|---|---|---|---|
| **`calculator`** | `True` | `expression: str` | **用**：精确算术与数学函数求值。<br>**不用**：纯文字推理、单位换算、符号微积分。 | `INVALID_ARGUMENTS` / `EXECUTION_ERROR`：仅支持 `+ - * / // % ** ()` 与 `sqrt/abs/round/min/max`，给出合法示例。 |
| **`weather`** | `True` | `city: str`, `day: Literal["today", "tomorrow"] = "today"` | **用**：查询城市实时/明日天气（本地 Mock 数据）。<br>**不用**：历史气象或非天气事实。 | `NOT_FOUND`：列出支持的城市清单，提示使用标准城市名重试。 |
| **`search`** | `True` | `query: str`, `top_k: int = Field(default=3, ge=1, le=5)` | **用**：检索通用知识摘要（本地 Mock 索引）。<br>**不用**：读取当前仓库文件（用 `read_docs`）或查天气。 | 空命中时不报错，提示换用更宽泛关键词；越界由校验器提示 `1..5`。 |
| **`list_docs`** | `True` | `subdir: str = "."`, `cursor: int = Field(default=0, ge=0)`, `limit: int = Field(default=200, ge=1, le=500)` | **用**：分页列出 `cwd` 内可用文档（自动跳过 `.git`/`.venv`/`.smallest-agent`/敏感 `.env*`，保留 `.env.example`）。<br>**不用**：读取文件具体内容。 | `ACCESS_DENIED`：路径越出 `cwd`。<br>`INVALID_ARGUMENTS`：游标越界时提示合法 `cursor` 范围。 |
| **`read_docs`** | `True` | `path: str`, `start_line: int = Field(default=1, ge=1)`, `max_lines: int = Field(default=120, ge=1, le=300)`, `cursor: str \| None = None`, `max_chars: int = Field(default=6000, ge=200, le=6000)` | **用**：按行/字符预算分页读取 `cwd` 内本地文本/Markdown 文档，支持 `<line>:<char_offset>` 游标续读。<br>**不用**：搜索外部信息或访问 `cwd` 外路径。 | `ACCESS_DENIED`：路径穿越与敏感文件拦截。<br>`NOT_FOUND`：提示先调用 `list_docs`。<br>`INVALID_ARGUMENTS`：游标格式或范围错误提示。 |
| **`todo_add`** | `False` | `title: str` | **用**：在当前会话（`session_id` 隔离）新增待办。<br>**不用**：写跨会话长期记忆。 | `INVALID_ARGUMENTS`：标题为空时提示提供简短明确的任务描述（`metadata` 返回 `todo_id`）。 |
| **`todo_list`** | `True` | `status: Literal["all", "open", "done"] = "all"` | **用**：查看当前会话内待办清单。<br>**不用**：查询其他窗口会话的待办。 | `INVALID_ARGUMENTS`：列出合法 `status` 枚举值 `"all" \| "open" \| "done"`。 |
| **`todo_complete`** | `False` | `todo_id: str` | **用**：将当前会话某条待办标为完成。<br>**不用**：无有效 `todo_id` 时盲猜。 | `NOT_FOUND`：提示先调用 `todo_list` 获取有效 `todo_id`。 |
| **`todo_delete`** | `False` | `todo_id: str` | **用**：删除当前会话某条待办。<br>**不用**：仅想标记完成时（应使用 `todo_complete`）。 | `NOT_FOUND`：提示先调用 `todo_list` 获取有效 `todo_id`。 |

---

## 6. 离线验证矩阵

| 验证维度 | 核心测试断言 |
|---|---|
| **静态 Schema 守卫** | 注册嵌套 `BaseModel`、自由 `dict`、缺少 `Field(description=...)` 或空 `ToolPromptSpec` 时，在 `ToolRegistry.register()` 立即失败；`ToolDefinition.input_schema` 无 `$defs` 且包含 `additionalProperties: false` |
| **`ValidationError` 清洗** | 缺失字段、多余字段、错误 `Literal`、数值越界时，`hint` 精准给出合法参数/范围，且不含 Pydantic 网址噪音 |
| **`tool_pipeline.py` & `loop.py`** | 覆盖全部 4 阶段短路路径：Stage 0 调度前取消（`skipped=True`）、Stage 1 未知工具/畸形 JSON/校验错误、Stage 2 策略抛错/`DENY`/HITL 批准/HITL 拒绝（`USER_REJECTED`）/HITL 等待中取消（`"用户中断"`）、Stage 3 执行超时/工具抛错/执行中取消（`"用户中断"`） |
| **9 个内置工具单测** | `calculator` AST 安全拦截（拒绝 `__import__`/属性访问）；`read_docs` & `list_docs` 路径穿越拦截、`max_chars` 预算截断、超长单行切分与游标续读（`tests/test_read_docs_cursor.py`）；`todo_*` 按 `session_id + cwd` 隔离且并发写 `todos.json` 不串扰 |
