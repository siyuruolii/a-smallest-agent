# 上下文管理、增量压缩与 Session 持久化架构设计

> Verified against: `main@8fb5cbf` (2026-12-16)

---

## 1. 设计目标与核心不变量（Prefix-Cache-First Architecture）

本设计围绕 **KV 前缀缓存最大化复用**、**大内容工具自截断与游标续读**、**轮次间常规压缩与模型超窗强制压缩**、以及 **多 Session 状态隔离与 TUI/CLI 重建** 五个目标展开，确立以下四条架构不变量：

1. **Frozen Session System Prompt**：每个 Session 在创建时将基础 `system_prompt` 快照固化写入 `SessionHeaderEntry.system_prompt`。在后续对话、重启恢复或全局配置变更后，该 Session 始终使用其冻结快照，**严禁每轮动态改写顶部 `system_prompt`**（不再把动态召回的 `Memory` 或变化中的 `Summary` 塞入顶层 `system_prompt`）。
2. **Strict Append-Only History**：在压缩发生前，已进入上下文窗口的 `MessageEntry` 严格保持 **append-only 字节不变**。取消现行 [context.py](file:///c:/Users/Lenovo/Desktop/a-smallest-agent/src/smallest_agent/session/context.py) 中“按轮次距离事后改写 3 轮前旧 `ToolMessage` 正文”的策略，改为在**工具自身输出层截断（附带游标续读）+ 线协议一次性 `max_tool_output_chars` 上限兜底**，确保历史消息入窗后永不中途改写，最大化命中 KV 前缀缓存。
3. **`<system-reminder>` Append-Only 合并**：所有动态状态变化（本轮召回的 `MemoryEntry`、Todo 变更或压缩/重启后的未完成 Todo 快照、上一轮 `interrupted` / `max_steps` 异常边界提醒、本轮触发的滑动窗口降级通知）统一封装为 `<system-reminder>`，作为 append-only 内容合并到**最近一轮的 `UserMessage`**，并通过结构化字段 `UserMessage.reminders` 随该 `MessageEntry` 持久化到 `session.jsonl`。线协议确定性重放保证缓存命中，而 UI 聊天主区仅渲染纯净 `UserMessage.content`。
4. **思考块（`thought`）隔离**：`AssistantMessage` 显式不包含 `thought` 字段。思考过程跨 Turn 既不进入上下文窗口，也不写入 `session.jsonl`，仅落盘于 `traces.jsonl`（`AssistantEndEvent.thought`）供 TUI Inspector 面板实时展示与历史回放。

---

## 2. 核心数据契约升级（`types.py` & `config.py`）

所有新增字段均提供向后兼容的默认值，保证旧版 `session.jsonl` 可无损反序列化与恢复。

### 2.1 `SessionHeaderEntry`（冻结会话级快照）

```python
class SessionHeaderEntry(_BaseSessionEntry):
    type: Literal["session_header"] = "session_header"
    session_id: str
    title: str = ""
    system_prompt: str = ""                 # 创建会话时冻结的 system_prompt 快照
    context_window_tokens: int | None = None
    created_at: datetime = Field(default_factory=utc_now)
```

- **向后兼容**：读取旧版 `session.jsonl` 时若 `system_prompt == ""`，重建窗口回退至当前运行时传入的 `base_system_prompt`。

### 2.2 `UserMessage`（支持 `reminders` 持久化与压缩块合并）

```python
class UserMessage(BaseModel, frozen=True):
    role: Literal["user"] = "user"
    content: str                            # 纯净用户输入，供 UI 聊天主区渲染
    reminders: list[str] = Field(default_factory=list)  # append-only 绑定的状态提醒
    timestamp: datetime = Field(default_factory=utc_now)

    def to_llm_content(self, compaction_block: str = "") -> str:
        """按固定顺序拼装线协议文本，保持前缀与历史回放确定性。"""
        parts: list[str] = []
        if compaction_block.strip():
            parts.append(compaction_block.strip())
        parts.append(self.content)
        if self.reminders:
            reminder_body = "\n".join(f"- {r}" for r in self.reminders)
            parts.append(f"<system-reminder>\n{reminder_body}\n</system-reminder>")
        return "\n\n".join(parts)
```

- **职责分离**：
  - `UserMessage.reminders` 随当轮 `MessageEntry` 写入 `session.jsonl`，重启或后续轮次重放该消息时生成完全一致的字节序列；
  - `compaction_block` 由内存上下文重建器在 `CompactionEntry` 锚定到的下一轮 `UserMessage` 上合并注入，不覆写历史 `MessageEntry`，且与 `CompactionEntry` 一起形成新窗口起点的确定性内容。

### 2.3 `DeterministicFacts` 与 `CompactionEntry`

```python
class DeterministicFacts(BaseModel, frozen=True):
    """由程序从被压缩轮次与权威状态中提取的确定性事实尾部，防止摘要失真。"""
    files_read: list[str] = Field(default_factory=list)        # 如 "docs/design/agent-loop.md (lines 1-120)"
    dirs_listed: list[str] = Field(default_factory=list)       # 如 "docs/"
    todo_refs: list[str] = Field(default_factory=list)         # 含状态演变，如 "todo_1 [open -> done]: Verify schema"
    tool_facts: list[str] = Field(default_factory=list)        # calculator/weather/search 精确键值锚点
    referenced_paths: list[str] = Field(default_factory=list)  # 正则提取的文件路径与 URL

    def render(self) -> str:
        """输出 <deterministic_facts>...</deterministic_facts> 文本块（空时返回 ''）。"""
        ...

class CompactionEntry(_BaseSessionEntry):
    type: Literal["compaction"] = "compaction"
    mode: Literal["structured", "sliding_window"] = "structured"
    trigger: Literal["threshold", "context_overflow"] = "threshold"
    summary: str = ""                       # LLM 生成的结构化摘要（sliding_window 模式可为空）
    deterministic_facts: DeterministicFacts = Field(default_factory=DeterministicFacts)
    first_kept_entry_id: str = ""           # 指向保留区下一轮 UserMessage；"" 表示锚定该 CompactionEntry 后的首条新 UserMessage
    compacted_count: int = 0                # 本次被折入压缩的 MessageEntry 条数
    compacted_turns: int = 0                # 本次被折入压缩的原子轮次数
    revision: int = 1                       # 1 = 首次结构化压缩；>=2 = 基于上一次压缩的增量增/删/改
    tokens_before: int = 0
    tokens_after: int = 0
    fallback_reason: str | None = None      # mode == "sliding_window" 时记录降级原因

    def render_block(self) -> str:
        """组合 <compaction_summary> + summary + deterministic_facts.render()。"""
        ...
```

### 2.4 运行时观测事件与快照（`types.py`）

- 新增 `AgentEvent` 变体 `ContextCompactedEvent`（同步写入 `traces.jsonl` 并驱动 TUI/CLI 实时刷新）：

```python
class ContextCompactedEvent(_BaseAgentEvent):
    type: Literal["context_compacted"] = "context_compacted"
    mode: Literal["structured", "sliding_window"]
    trigger: Literal["threshold", "context_overflow"] = "threshold"
    revision: int
    tokens_before: int
    tokens_after: int
    compacted_turns: int
    fallback_reason: str | None = None
```

- `ContextSnapshot` 扩展水位与压缩观测字段：

```python
class ContextSnapshot(BaseModel, frozen=True):
    system_prompt: str
    history: list[Message] = Field(default_factory=list)
    recalled_memories: list[str] = Field(default_factory=list)
    pending_entries: list[SessionEntry] = Field(default_factory=list)
    estimated_tokens: int = 0
    context_window_tokens: int = 128000
    usage_ratio: float = 0.0
    active_compaction: CompactionEntry | None = None
    compaction_event: ContextCompactedEvent | None = None
    compaction_block: str = ""
```

### 2.5 配置项扩展（`config.py`）

在 `AgentConfig` 中新增上下文水位与压缩控制参数，并添加 `@model_validator` 确保 `compaction_low_watermark_ratio < compaction_trigger_ratio`：

| 字段名 | 默认值 | 约束 | 说明 |
|---|---|---|---|
| `context_window_tokens` | `128000` | `>= 256` | 模型上下文窗口 Token 上限 |
| `compaction_trigger_ratio` | `0.75` | `(0.0, 1.0)` | 轮次间触发常规上下文压缩的高水位比例 |
| `compaction_low_watermark_ratio` | `0.50` | `(0.0, 1.0)`，且 `< trigger` | 常规压缩失败时降级滑动窗口移除旧轮次的目标低水位比例 |
| `compaction_protected_turns` | `2` | `>= 1` | 常规压缩时强制保留的最近完整原子轮次数 |
| `compaction_timeout_s` | `45.0` | `> 0` | 单次结构化压缩 LLM 调用超时（秒） |

---

## 3. 大内容工具结果截断与游标续读协议（`tools/read_docs.py` & `types.py`）

### 3.1 为什么必须在工具自身层截断

现行 [read_docs.py](file:///c:/Users/Lenovo/Desktop/a-smallest-agent/src/smallest_agent/tools/read_docs.py) 仅限制 `max_lines`（默认 `120`、上限 `300`），但未控制字符预算。当读取宽行文件（如 minified JSON、超长日志单行、长表格 Markdown）时，单次输出可达数万字符；若等到下游 [openai_adapter.py](file:///c:/Users/Lenovo/Desktop/a-smallest-agent/src/smallest_agent/llm/openai_adapter.py) 在 `max_tool_output_chars=8000` 处盲截断，LLM 既看不到尾部丢失提示也无法从行内字符偏移精确续读。

因此确立双层防线：**大内容工具（`read_docs` / `list_docs`）自身执行受控预算截断并签发续读游标** + **传输层 `ToolResult.to_llm_content(max_chars)` 一次性确定性兜底**。

### 3.2 `read_docs` 游标续读设计（兼容扁平 Schema 守卫）

1. **扁平参数扩展（`ReadDocsArgs`）**：
   - `cursor: str | None = Field(default=None, description=...)`：续读游标，格式为 `'<line>:<char_offset>'`（`line` 为 1-based 行号，`char_offset` 为 0-based 行内字符偏移，例如 `'43:0'` 或超长单行 `'1:5800'`）。传入 `cursor` 时优先生效并覆盖 `start_line`；格式非法或越界返回 `INVALID_ARGUMENTS` + 自愈 `hint`。
   - `max_chars: int = Field(default=6000, ge=200, le=6000, description=...)`：单页正文字数预算，上限严格控制在 `6000`（预留足够空间给行号前缀、页眉及尾部续读指示，确保总输出严格小于 `max_tool_output_chars=8000`，绝不被传输层二次截断）。
2. **双维度预算截断算法（同时受 `max_lines` 与 `max_chars` 约束）**：
   - **常规多行截断**：逐行累计输出长度（含 `"{line_no}: "` 行号前缀与换行）；若加上下一行会超出 `max_chars`（且本页至少已读取 1 行），停在当前整行 `end_line`，计算 `next_cursor = f"{end_line + 1}:0"`。
   - **超长单行切分**：若起始单行从 `char_offset` 起自身即超过剩余 `max_chars` 预算，则仅截取当前行片段 `line[char_offset : char_offset + avail]`（输出标注 `(part @offset=...)`）：
     - 若该行仍有剩余字符，返回 `next_cursor = f"{line_no}:{char_offset + avail}"`；
     - 若该行恰好读完且文件后方还有更多行，返回 `next_cursor = f"{line_no + 1}:0"`。
3. **显式告知 LLM 截断事实与续读方法**：
   - 当 `truncated=True` 时，在 `output` 尾部固定追加不可被裁掉的续读指引：
     ```text
     [TRUNCATED: returned lines <start>..<end> of <total> (<returned_chars> chars; ~<remaining_chars> chars remaining). To continue reading, call read_docs(path='<rel_path>', cursor='<next_cursor>').]
     ```
   - `ToolExecutionOutput.metadata` 补充：`truncated: bool`、`returned_chars: int`、`remaining_chars: int`、`next_cursor: str | None`、`cursor: str`。

### 3.3 `list_docs` 与全局兜底截断（`ToolResult.to_llm_content`）

1. **`list_docs` 分页扩展**：`ListDocsArgs` 新增可选扁平参数 `cursor: int = Field(default=0, ge=0)` 与 `limit: int = Field(default=200, ge=1, le=500)`（默认 200 条）；若目录文件总数超出单页上限，在尾部明确输出 `[TRUNCATED: showing <shown> of <total> files. Call list_docs(subdir='<subdir>', cursor=<next_cursor>) to continue.]`。
2. **`ToolResult.to_llm_content(max_chars=...)` 全局兜底**：
   - 对其他未自带分页的工具，若返回体超过 `max_tool_output_chars`，按固定长度一次性截取并在尾部输出醒目提示：
     - 若 `metadata` 中存在 `next_cursor`，保留续读游标提示；
     - 否则输出 `... [TRUNCATED: omitted <omitted> chars; narrow query parameters if needed]`。
   - 该截断在工具消息首次进入线协议时确定性生效，不随轮次推进事后改写，全面保护 KV 前缀缓存。

---

## 4. 上下文压缩引擎与轮次间检查点（`session/context.py` + `harness.py`）

### 4.1 依赖倒置与五层边界守卫

为保持仓库强制的单向无环分层（`session/` 严禁导入 `llm/`、`runtime/` 或 `harness.py`），在 [context.py](file:///c:/Users/Lenovo/Desktop/a-smallest-agent/src/smallest_agent/session/context.py) 中定义窄口协议 `CompactionRunner`：

```python
class CompactionRunner(Protocol):
    async def compact(self, req: LLMRequest) -> str: ...
```

- 由 [harness.py](file:///c:/Users/Lenovo/Desktop/a-smallest-agent/src/smallest_agent/harness.py) 提供薄适配器 `AdapterCompactionRunner(adapter, timeout_s=...)`，复用 `ProviderAdapter.stream(req)` 聚合 `TextDelta` / `AssistantDone.text`（超时或 `ProviderError` 透传交由压缩引擎收敛处理）。

### 4.2 常规压缩检查点：严格放在「轮次之间」（Turn Boundary）

与在用户输入前阻塞触发不同，本设计将常规 75% 压缩检查点明确放在**每一轮完整执行完毕之后**（即一对 `UserMessage` 与闭合的 `AssistantMessage` + `ToolMessage...` + 终态 `AssistantMessage` 全部写入 `session.jsonl`、且 `TurnEndEvent` 即将收口前）：

```text
[Turn N 执行期]
  TurnStart (assemble window strictly append-only, zero compaction delay)
    ──▶ run_loop (step 1..s) ──▶ 闭合写入 MessageEntry(user/assistant/tool)
    ──▶ MemoryManager.record_turn()
    ──▶ 【轮次间检查点 (Between-Turn Checkpoint)】
          1. 用本轮最后一步实测 usage.prompt_tokens + completion_tokens 评估当前窗口水位
          2. 若 tokens >= 75% * context_window_tokens:
               立刻复用刚热完的 KV 前缀缓存发起结构化压缩 ──▶ 落盘 CompactionEntry
               发出 ContextCompactedEvent（更新 TUI 水位与分割线）
    ──▶ TurnEndEvent
```

**置于轮次之间的三大收益**：
1. **实测计量最准**：刚拿到本轮末步真实的 `usage.prompt_tokens + completion_tokens`（冷启动或无 `usage` 的 `FakeAdapter` 时回退 `estimate_context_tokens(system_prompt, tools, messages)`）。
2. **缓存命中最高**：服务端刚完成该轮推理，KV Prefix Cache 处于最热状态（0 秒空窗），不会因为用户阅读思考几分钟后缓存过期而失效。
3. **交互零等待**：压缩在当前轮收尾阶段完成，下一轮用户发消息时直接命中已压缩好的轻量窗口。

### 4.3 原子轮次切分与「保护最近 2 个完整轮次」

基于 `_group_atomic_turns(active_entries)` 将当前生效区（最后一条 `CompactionEntry` 锚点之后的所有 `MessageEntry`）切分为原子轮次 `[T_1, T_2, ..., T_k]`，绝不拆散 `AssistantMessage.tool_calls` ↔ `ToolMessage` 配对：

| 活跃原子轮次数 `k` | 被压缩前缀区间 | 受保护区间 | `first_kept_entry_id` 落点与合并目标 |
|---|---|---|---|
| `k > 2`（常规） | `[T_1 .. T_{k-2}]` | `[T_{k-1}, T_k]`（最近 2 个完整轮次） | `T_{k-1}.raw_entries[0].entry_id`（合并到 `T_{k-1}` 的 `UserMessage`） |
| `k == 2`（边界） | `[T_1]` | `[T_2]`（最近 1 个完整轮次） | `T_2.raw_entries[0].entry_id`（合并到 `T_2` 的 `UserMessage`） |
| `k == 1`（超长单轮） | `[T_1]` | 无历史保留轮次 | `""`（锚定该 `CompactionEntry` 之后出现的第一条新 `UserMessage`，即下一轮 `U_{next}`） |
| `k == 0` | 无可压缩历史 | 跳过压缩 | 不生成 `CompactionEntry` |

> **窗口重建锚定规则（Append-Only 零覆写）**：
> - 当 `first_kept_entry_id != ""`：加载 `first_kept_entry_id` 及其后的 `MessageEntry`，并将 `CompactionEntry.render_block()` 合并至首条 `UserMessage` 顶部；
> - 当 `first_kept_entry_id == ""`：加载该 `CompactionEntry` 之后才写入的 `MessageEntry`（即下一轮及之后的对话），并将 `CompactionEntry.render_block()` 合并至其中第一条 `UserMessage` 顶部。

### 4.4 前缀缓存复用的压缩调用链路

为最大化复用推理服务端的 KV Prefix Cache，**轮次间压缩请求直接沿用刚推理完的序列前缀**，仅剥离受保护的最近 2 轮，并在被压缩区间尾部追加压缩指令：

```text
[Turn N 末步实际发送并缓存的线协议序列]
  system_prompt (frozen) | tools | U_1, A_1, ..., T_{k-2} | T_{k-1}, T_k
  ▲──────────────────────────────────────────────────────▲
  └─────────────── 严格共享前缀（刚热完，100% 命中 KV Cache）

[轮次间首次压缩调用 (revision = 1)]
  system_prompt (frozen) | tools | U_1, A_1, ..., T_{k-2} | User(FIRST_COMPACTION_PROMPT)
                                   ▲──────────────────────▲
                                   └─ 仅摘要这段，避免复述受保护的 T_{k-1}, T_k

[下一轮 Turn N+1 起的新活跃窗口（从 T_{k-1} 起继续 append-only 累积 KV Cache）]
  system_prompt (frozen) | tools | User(C_1 + U_{k-1}) | A_{k-1} ... | T_k | User(U_{N+1} + reminder)

[再次触达 75% 的增量压缩调用 (revision >= 2)]
  system_prompt (frozen) | tools | User(C_1 + U_{k-1}) ... T'_{k-2} | User(INCREMENTAL_COMPACTION_PROMPT)
                                   ▲──────────────────────▲
                                   └─ 基线 C_1 已在前缀缓存中，模型基于基线执行 ADD / MODIFY / DELETE
```

### 4.5 结构化模板、增量增删改与冲突演变保留（`A → B`）

#### 固定 4 节结构化输出模板

```markdown
## Goal & Constraints
## Decisions & State Evolution
## Completed Work
## Active Context & Open Items
```

#### 冲突消解硬约束（显式保留变化过程 `A → B`）

1. **禁止静默覆盖**：当用户目标、技术方案、参数配置、文件路径或待办状态从 `A` 变更为 `B` 时，**严禁直接删除 `A` 只写 `B`**，必须在 `## Decisions & State Evolution` 中显式写出演变过程：
   - 格式示例：`- [方案变更] 原方案 A → 变更为 B（原因：...）`
2. **增量压缩（`revision >= 2`）增/删/改协议**：
   - 指示模型基于前缀首部已包含的 `C_{n-1}` 基线输出更新后的完整 4 节结构化摘要：
     - **ADD（增）**：补充基线之后新确立的目标、决策、已完成工作与未决事项；
     - **MODIFY（改）**：若新轮次推翻或修正了基线中的既有结论 `A`，将其更新为 `A → B（原因：...）`；
     - **DELETE（删）**：移除已被解决或失效的临时过程噪音（如已修复的中间报错、已废弃的试探性尝试），同时保留关键决策演变链。

### 4.6 程序提取确定性尾部（`DeterministicFacts`）

为彻底消除 LLM 摘要中路径、行号、游标、ID 与数值的幻觉/失真，纯确定性函数 `extract_deterministic_facts(prior_facts, compacted_entries, current_todos)` 从被压缩轮次的 `ToolMessage.metadata`、正则路径扫描及 `todos.json` 权威状态中无损提取与增量合并：
- **`files_read`**：`read_docs` 的 `doc_path`、已读行范围/游标；
- **`dirs_listed`**：`list_docs` 的 `subdir`；
- **`todo_refs`**：结合 `todo_*` 调用与当前 `todos.json`，记录精确 `todo_id`、标题与状态演进（如 `todo_1 [open -> done]: Verify schema`）；
- **`tool_facts`**：`calculator`（`expression = value`）、`weather`（`city (day): condition`）、`search`（`query -> doc_ids`）精确锚点；
- **`referenced_paths`**：正则提取精确工作区相对路径与 URL。

提取结果由程序直接拼接于 `<compaction_summary>` 尾部的 `<deterministic_facts>...</deterministic_facts>`，不经过 LLM 二次转写。

### 4.7 常规压缩校验与失败降级（滑动窗口至 50% 低水位）

仅针对**轮次间常规 75% 压缩（`trigger="threshold"`）**启用滑动窗口降级；任一校验条件不满足即触发降级：
- `CompactionRunner.compact()` 抛错、超时（`compaction_timeout_s`）或被取消；
- 返回正文为空，或未包含必需的 4 个结构化分节标题；
- 合并新摘要 + 受保护轮次后的估算 Token 仍 `>= context_window_tokens * compaction_trigger_ratio`。

**降级动作（`mode = "sliding_window"`）**：
1. 按原子轮次从当前活跃窗口头部逐轮 `pop(0)` 移除最早完整轮次（始终保持 `validate_protocol_sequence` 合法），直到剩余窗口估算 Token `<= int(context_window_tokens * compaction_low_watermark_ratio)`（默认 50%），或仅剩最小保留边界；
2. 将被移出轮次及前序基线的确定性锚点合并进 `DeterministicFacts`；
3. 落盘 `CompactionEntry(mode="sliding_window", trigger="threshold", fallback_reason=..., ...)`；
4. 在**下一轮进入时的 `UserMessage.reminders`** 中注入降级通知（持久化该标记或由状态判定在下一条新建 `UserMessage` 附着），告知模型早期原对话已滑出窗口，需结合 `<deterministic_facts>` 与工具（如 `read_docs` / `todo_list`）按需回查。

---

## 5. 模型侧上下文窗口超限：强制压缩与可读报错

当底层模型（即使未达本地估算的 75% 阈值，或因单轮大上下文/系统真实 Token 计数差异）真实返回**上下文窗口超限错误**时，绝不静默丢弃消息或使用滑动窗口糊弄过去，而是执行**强制结构化压缩 → 单次恢复重试 → 失败则明确报错并展示在前端**。

### 5.1 错误传播与恢复状态机

```text
run_loop() 调用 adapter.stream(req)
  │
  ▼ [Provider 返回 400/413/422 context_length_exceeded / prompt too long]
OpenAIAdapter._classify_exception()
  └──▶ 抛出 ProviderError(code="CONTEXT_LENGTH_EXCEEDED", retryable=False, partial=False)
         (绝不在 Adapter 层原样重试)
  │
  ▼ [run_loop() 发出 StepEnd(outcome="error") → TurnEnd(status="error", error=ErrorInfo("CONTEXT_LENGTH_EXCEEDED"))]
TurnStream._drive() 拦截（且 _persist_closed_step 因 outcome="error" 未写半截步骤，磁盘干净）
  │
  ├──▶ 若本轮已尝试过强制压缩 (forced_compaction_attempted == True):
  │      └── 终止恢复，收敛为 TurnStatus="error" (code="CONTEXT_OVERFLOW_COMPACTION_FAILED")
  │          并向前端发出可读报错
  │
  └──▶ 若尚未尝试强制压缩 (forced_compaction_attempted == False):
         └── 调用 ContextBuilder.force_compact_on_overflow(...)
               ├── 严格禁止滑动窗口降级 (allow_sliding_window_fallback=False)
               ├── 优先按保护 2 轮尝试结构化压缩；若仍超限或 k <= 2，依次收缩保护轮次 (2 → 1 → 0) 重试结构化压缩
               ├── 【强制压缩成功】──▶ 落盘 CompactionEntry(mode="structured", trigger="context_overflow")
               │                       发出 ContextCompactedEvent
               │                       使用压缩后历史 + 本轮已闭合步骤，继续 run_loop()（剩余 max_steps - steps_so_far）
               └── 【强制压缩失败（无历史可压 / 超时 / 仍超限 / 结构不合法）】
                                   ──▶ 不降级滑动窗口！直接收敛为 TurnStatus="error"
                                       发出 TurnEndEvent(error=ErrorInfo(code="CONTEXT_OVERFLOW_COMPACTION_FAILED", message=<可读中文说明>))
```

### 5.2 各层实现契约

1. **`llm/openai_adapter.py`**：
   - 在 `_classify_exception()` 中，对 `openai.BadRequestError` / `openai.UnprocessableEntityError` / `HTTP 400, 413, 422` 检查响应体 `code` 与错误消息模式（`context_length_exceeded`、`maximum context length`、`prompt is too long`、`too many tokens`、`exceeds the context window`、`input.*too long`），归一化为 `ProviderError(code="CONTEXT_LENGTH_EXCEEDED", message=..., retryable=False, partial=False)`。
2. **`harness.py`（`TurnStream._drive()`）**：
   - 由于 `TurnStream` 持有当前 `Turn` 已闭合步骤的持久化记录，且 `outcome == "error"` 时 `_persist_closed_step()` 不会向 `session.jsonl` 写入失败那一步的半截消息，因此磁盘和上下文随时处于可安全重入状态。
   - **避免冗余写入 `UserMessage`**：若失败发生在第 1 步，强制压缩恢复重试时直接重建上下文即可，不重复追加第二条 `MessageEntry(UserMessage)`。
   - **明确报错边界**：若强制压缩失败（包含当前无历史轮次可压——例如首轮单条用户输入或单步超长工具输出本身就撑爆模型窗口），构造可读中文错误 `ErrorInfo(code="CONTEXT_OVERFLOW_COMPACTION_FAILED", message=...)` 并发出终态 `TurnEndEvent`，绝不降级成静默截断。
3. **前端可读报错展示（`ui/tui.py` & `ui/cli.py`）**：
   - 修复现行 [tui.py](file:///c:/Users/Lenovo/Desktop/a-smallest-agent/src/smallest_agent/ui/tui.py) 在 `TurnEndEvent` 时仅更新状态栏而未把 `event.error` 写进 `#chat-log` 的问题。
   - 在 `ui/` 提供统一的错误格式化函数 `format_user_error(error: ErrorInfo) -> str`：
     - `CONTEXT_OVERFLOW_COMPACTION_FAILED` → `"上下文长度超出模型限制，且强制压缩未能释放足够空间。请缩短单次输入、分步使用游标读取大文件，或新建 Session 后重试。"`（附简明详情）；
     - `CONTEXT_LENGTH_EXCEEDED` → `"请求上下文超出模型最大窗口限制，请压缩会话或新建 Session 后重试。"`；
     - 其他常见错误（`TIMEOUT` / `RATE_LIMIT` / `AUTHENTICATION_ERROR` / `CONNECTION_ERROR`）统一给出人类可读中文说明 + 原始错误摘要。
   - **TUI**：
     - `#chat-log` 显眼输出 `[Error] <可读中文提示>`；
     - `#status-bar` 更新为 `Session: <sid[:8]> | Ctx: ... | Status: error (<code>)`；
     - `#inspector-log` 追加记录完整技术细节 `[error] code=... message=...`（重启恢复读取 `traces.jsonl` 时亦可回放）。
   - **CLI**：
     - `_TurnPrinter` 同步支持 `ContextCompactedEvent`（打印 `[compacted] ...`）与 `[error] <可读中文提示>`。

---

## 6. `<system-reminder>` 组装与持久化边界

### 6.1 注入来源（克制、按需、增量）

仅在以下 4 类真实状态变化发生时，才向当轮新建的 `UserMessage.reminders` 追加条目（无变化时不产生任何空壳标签）：

| 来源 | 触发时机 | 是否写入 `UserMessage.reminders` | 原因 |
|---|---|---|---|
| **召回的 Memory** | `LightweightMemoryManager.recall()` 返回非空列表 | **是**（按条附带 `[source \| timestamp] content`） | 替代原先修改顶层 `system_prompt` 的做法，保住前缀缓存且同样抗压缩 |
| **Todo 状态快照/变化** | 上一轮修改了 `todos.json`，或本轮紧接压缩/重启恢复且存在未完成 Todo | **是** | 避免模型遗忘当前会话待办，且不每轮无变化重复刷屏 |
| **边界异常承接** | 上一轮结束状态为 `interrupted` / `max_steps` / `error` | **是** | 提示模型上一轮执行未完整收口，需要结合现状决定继续或确认 |
| **滑动窗口降级通知** | 上一轮轮次间压缩回退到了 `sliding_window` 模式 | **是** | 提示模型早期原对话已被滑出，优先依赖 `<deterministic_facts>` 与游标工具回查 |

> **禁止注入**：精确到秒的实时时间戳、无变化的静态系统信息、逐 token 耗时等高频变化噪音。

### 6.2 持久化与双视图规则

- **为什么 `UserMessage.reminders` 需要持久化**：若只存在内存中而不写入 `session.jsonl`，下一轮重放历史消息时该条 `UserMessage` 的文本就会发生变化，从而击穿前缀缓存。因此将其作为 `UserMessage.reminders` 随 `MessageEntry` 一并追加写入 `session.jsonl`。
- **UI 过滤隔离**：TUI 聊天主区与 CLI 历史回放仅渲染 `UserMessage.content`，不会把 `<system-reminder>` 或 `<compaction_summary>` 暴露在用户气泡里。
- **文档同步**：后续实施阶段将同步更新 `AGENTS.md` 与 `README.md` 中的 Memory 放置说明（明确从“顶层 `system_prompt` 固定槽位”演进为“基于前缀缓存保护的 append-only `<system-reminder>` 注入”，并保持同样抗压缩语义）。

---

## 7. Session 持久化与 TUI 重建设计（`session/store.py` & `ui/tui.py`）

### 7.1 `SessionStore` 会话状态摘要视图

`SessionStore`（不反向导入 `tools/`）新增会话状态聚合只读模型与查询方法 `load_session_state(session_id)`：
1. 读取 `<cwd>/.smallest-agent/sessions/<sid>/session.jsonl`：`SessionHeaderEntry`（含冻结 `system_prompt`）、全部 `MessageEntry`、最新 `CompactionEntry`、全部 `MemoryEntry`；
2. 读取 `<cwd>/.smallest-agent/sessions/<sid>/todos.json`：通过标准 `json` 只读解析当前会话隔离的待办列表（不存在时返回空列表）；
3. 汇总当前活跃窗口 Token 水位与压缩次数，供 TUI / CLI 即时展示。

### 7.2 TUI（`ui/tui.py`）新建/切换 Session 与状态重建

在现有 [tui.py](file:///c:/Users/Lenovo/Desktop/a-smallest-agent/src/smallest_agent/ui/tui.py) 左侧 Session 列表（`Ctrl+N` / `+ New Session` 创建、`ListView` 选择切换）的基础上，补充完整的**基于持久化 Entry 的状态重建与实时同步**：

1. **聊天主区（`#chat-log`）**：
   - 使用 `get_chat_history(sid, include_compaction=True)` 顺序渲染纯净 `UserMessage.content` 与 `AssistantMessage.content`；
   - 在 `CompactionEntry` 位置渲染一行紧凑分隔提示（标注 `structured #N` 或 `sliding_window fallback`、触发原因 `threshold`/`context_overflow` 及前后 Token 变化）；
   - 失败轮次在 `#chat-log` 渲染 `[Error] <可读中文提示>`。
2. **状态栏（`#status-bar`）**：
   - 切换 Session 或每次 Turn / Compaction 结束后实时刷新上下文水位：
     `Session: <sid[:8]> | Ctx: <pct>% (<est>/<window>) | Status: <Ready|Running|error>`
3. **Inspector 面板（`#inspector-log` & `#inspector-summary`）**：
   - 切换或重启恢复时，基于 `SessionStore` + `Tracer` 重建展示：
     - 顶部汇总：`Ctx: 38% | Compactions: 1 | Todos: 2 open | Memories: 3 | Traces: 18`；
     - 当前生效的结构化 `Summary` 与 `DeterministicFacts`（含文件路径、游标与 Todo 演进）；
     - 当前 Session 独立的 `todos.json` 列表（`[open]` / `[done]`）；
     - 持久化 `MemoryEntry` 与来自 `traces.jsonl` 的历史 `[thought]` / `[tool:start]` / `[tool:end]` / `[context_compacted]` / `[error]` 事件；
   - 运行期间监听 `ContextCompactedEvent` 与 `TurnEndEvent(error=...)`，实时更新所有面板。

---

## 8. 关键取舍与离线验证矩阵

### 核心取舍

| 取舍点 | 选择 | 放弃方案 | 原因 |
|---|---|---|---|
| **大内容工具截断** | 工具自身按 `max_chars=6000` + `cursor` 分页截断并显式告知 LLM | 仅靠 `OpenAIAdapter` 在 `8000` 字符处盲截 | 盲截会导致信息丢失且模型不知如何精准续读 |
| **常规压缩检查点** | 严格放在**轮次之间**（Turn 闭环落盘后） | 每轮用户提交前才检查压缩 | 轮次后既有真实 `usage`，又刚热完 KV 前缀缓存且不阻塞下次输入 |
| **历史消息不可变性** | 一次性入窗截断，压缩前历史字节严格 append-only | 按轮次推进动态改写 3 轮前旧 `ToolMessage` | 动态改写历史会每轮击穿 KV 前缀缓存 |
| **动态状态放置** | append-only 合并入最近一轮 `UserMessage.reminders` 并落盘 | 拼在顶层 `system_prompt` 或仅内存拼接 | 冻结 `system_prompt` 保住全前缀缓存，落盘保证重启重放字节一致 |
| **模型超窗兜底策略** | 触发 1 次强制结构化压缩并重试；失败直接明确报错 | 静默降级为滑动窗口丢消息或无限重试 | 真实超窗时静默丢消息会导致不可控失忆，明确报错更安全透明 |

### 离线验证矩阵（`uv run pytest`，零真实 API Key 依赖）

1. **大内容工具截断与游标续读**：验证 `read_docs` 超长多行与超长单行在 `max_chars` 预算处精准截断、输出明确 `[TRUNCATED ... cursor=...]` 提示，LLM 携 `cursor` 连续翻页无遗漏无重复且不被传输层二次盲截；验证 `list_docs` 分页游标与 `ToolResult.to_llm_content()` 兜底提示。
2. **Frozen System Prompt 一致性**：创建 Session 后修改默认配置 `system_prompt` 并重启重建，验证旧 Session 仍严格使用首次冻结在 `SessionHeaderEntry.system_prompt` 中的快照。
3. **前缀缓存不变性（正常轮次 + 轮次间压缩）**：使用记录 `LLMRequest` 序列的 Spy/FakeAdapter 验证：连续多轮工具调用中历史字节序列 100% 为前一轮严格前缀；轮次间触发压缩时，压缩请求前缀与刚结束的那轮末步请求前缀字节完全一致。
4. **`<system-reminder>` 合并与 UI 隔离**：验证召回记忆、Todo 变更、异常/降级提醒合并进当轮 `UserMessage.reminders` 并持久化到 `session.jsonl`，且 `get_chat_history()` / TUI 聊天主区仅显示纯净 `UserMessage.content`。
5. **轮次间 75% 触发与保护最近 2 个完整轮次**：验证未达 75% 不触发；达到 75% 后在完整 Turn 结束瞬间触发，分别覆盖 `k > 2`、`k == 2`、`k == 1`（`first_kept_entry_id == ""` 锚定下一轮新 `UserMessage`）场景，且不拆散 `tool_call` ↔ `ToolMessage` 配对。
6. **首次结构化压缩 & 二次增量更新（`A → B` 冲突消解）**：验证 `revision=1` 生成 4 节结构化模板；产生冲突变更（方案 `A → B`）并再次触发压缩时，`revision=2` 的请求前缀包含 `C_1` 基线并保留 `A → B` 演变过程。
7. **确定性尾部提取**：验证多次 `read_docs`、`todo_*`、`calculator`/`weather`/`search` 后压缩，`<deterministic_facts>` 无损保留精确路径、范围与 Todo 状态演进。
8. **常规压缩失败降级滑动窗口至 50% 低水位**：模拟轮次间压缩超时/抛错/空输出/缺少分节标题，自动降级为 `mode="sliding_window"` 移除最早原子轮次直到 `<= 50%`，通过 `validate_protocol_sequence` 校验并向下一轮注入降级 `<system-reminder>`。
9. **模型侧超窗强制压缩与可读报错**：模拟 `ProviderError("CONTEXT_LENGTH_EXCEEDED")` 时自动执行强制结构化压缩（禁止滑动窗口降级）并单次重试恢复；模拟强制压缩失败或重试仍超窗时，返回 `CONTEXT_OVERFLOW_COMPACTION_FAILED`，且 TUI `#chat-log` 与 CLI 显示清晰可读中文报错。
10. **多 Session 隔离与 TUI 重建**：验证在 TUI 中新建/切换不同 Session 窗口时，各自独立重建聊天历史、压缩分隔条、上下文水位百分比、`todos.json`、结构化摘要及 `traces.jsonl` 中的历史思考块与错误记录。
