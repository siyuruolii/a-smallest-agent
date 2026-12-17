# AI Prompt 与问题解决记录

本文档整理 `a-smallest-agent` 四个核心开发会话中的原始需求 Prompt、AI 架构设计方案、关键取舍，以及实际排查解决的问题。所有文件路径、符号名、提交哈希与测试结果均对应当前仓库实现。

---

## 1. 原始 Prompt 与 AI 解决记录

### 会话 1：核心 Agent Loop、工具子系统与 MVP 落地（`7711b88` → `8fb5cbf`）

1. **无状态 Loop + 窄口 Adapter + Harness 分层**
   - **原始 Prompt**：
     > 先来看agent loop的实现，首先agent本身无状态，用一个harness.py组装运行时所需的上下文，再将上下文传递给loop.py执行loop。loop是一个异步生成器，将agent运行时的事件yield出去，供前端，session持久化或者trace消费。为了屏蔽不同provider之间的差异，用一个adapter作为窄口，将底层的llm的流式片段转换成助手事件，进一步将助手事件转换成agent运行时事件。
   - **AI 解决**：
     - 确立五层严格单向无环架构，定义不可变 Pydantic v2 契约（[`src/smallest_agent/types.py`](../src/smallest_agent/types.py)）。
     - 将 `ProviderAdapter`（[`llm/base.py`](../src/smallest_agent/llm/base.py)）约束为产出 `AssistantEvent` 的窄口，无状态异步生成器 [`run_loop()`](../src/smallest_agent/runtime/loop.py) 产出 `AgentEvent`，有状态上下文组装与落盘统一收口到 [`harness.py`](../src/smallest_agent/harness.py)（初版拆分过 `turn_stream.py`，后重构收敛为 [`driver.py`](../src/smallest_agent/driver.py) 入口 → `harness.py` → `loop.py`）。

2. **中途中断时的协议配对约束**
   - **原始 Prompt**：
     > 若中途中断，需要构造一个空的tool_result与tool_call配对，失败原因写明是用户中断
   - **AI 解决**：
     - 在工具执行路径实现 `reconcile_interrupted_tool_calls()`（现位于 [`runtime/tool_pipeline.py`](../src/smallest_agent/runtime/tool_pipeline.py)），当步内中断或取消发生时，为正在执行及尚未启动的 `tool_calls` 统一生成 `ToolResult(ok=False, output="", error_code="INTERRUPTED", error="用户中断", interrupted=True)`，并通过 `validate_protocol_sequence()` 保证每步落盘的 `AssistantMessage.tool_calls` 与 `ToolMessage` 严格 1:1 配对。

3. **事件对称性、协作式取消与 `SessionEntry` 持久化模型**
   - **原始 Prompt**：
     > 为什么没有对应的endevent；用户的取消是协作式的，统一在loop.py中的安全检查点响应中断即可；event是瞬时的事件，比如持久化时，需要将一个完整的助手消息封装成一个session的entry来持久化，为什么要entry，因为entry作为最终的持久化事实，entry不仅存消息比如user，assistant，还存compaction之类的事件，然后用户重启时通过持久化entry重建上下文窗口，同时用户界面可以根据entry类型过滤，只展示用户，助手消息，不必把所有entry展示给用户
   - **AI 解决**：
     - 收敛出对称的 `AgentEvent` 生命周期树（`Turn` / `Step` / `Assistant` / `Tool` 均成对发出 `Start` 与 `End` 事件）；去掉外部硬取消补救层，改由 `CancelToken` 在 `loop.py` 3 个检查点统一协作响应。
     - 正式区分瞬时 `AgentEvent` 与 append-only 持久化事实 `SessionEntry`（`SessionHeaderEntry`、`MessageEntry`、`CompactionEntry`），支撑重启重建上下文窗口与界面按类型过滤历史消息（详见 [`docs/agent-loop.md`](agent-loop.md)）。

4. **工具数据结构与 Prompt Engineering 规范**
   - **原始 Prompt**：
     > 然后来讨论工具设计，需要什么数据结构（tooldefinition，agenttool，toolresult，toolregistry），tool schema（name，description，input schema：tool的设计一大部分时prompt engineering，参数最好为强类型，避免嵌套，讲清楚什么时候该用这个工具，什么时候不用，边界在哪，参数怎么填，一些好的few shot，可自愈的错误信息）
     >
     > 请你进行补充或者纠正
   - **AI 解决**：
     - 在 [`tools/base.py`](../src/smallest_agent/tools/base.py) 与 [`tools/registry.py`](../src/smallest_agent/tools/registry.py) 落地四个核心数据结构与五段式 `ToolPromptSpec` 渲染模板。
     - 注册期静态守卫封禁 `$defs`/`$ref`、嵌套 `object` 与自由 `dict`，同时放行一维标量列表（如 `list[str]`）；参数校验采用 `strict=False` + `extra="forbid"`，并对 `ValidationError` 做清洗，输出带 `error_code` 与 `hint` 的自愈 `ToolResult`。
     - 落地 9 个扁平原子工具（`calculator`、`weather`、`search`、`list_docs`、`read_docs`、`todo_add`、`todo_list`、`todo_complete`、`todo_delete`，详见 [`docs/tools.md`](tools.md)）。

5. **工具执行 Pipeline 归属运行时 Loop**
   - **原始 Prompt**：
     > 没有问题，另外工具执行的pipeline放在loop.py中，因为一个工具执行可能要经过权限校验，HITL阻塞，最终执行工具，且中间任意一步都可能直接结束，生成toolresult
   - **AI 解决**：
     - 将 `ToolRegistry` 收敛为纯注册目录与校验原语，把 4 阶段工具执行 Pipeline（调度前取消检查 → 查表与参数校验 → 权限策略与 HITL 门控 → 超时/取消受控执行）归属运行时层（初版置于 `runtime/loop.py`，后平铺拆出至 [`runtime/tool_pipeline.py`](../src/smallest_agent/runtime/tool_pipeline.py)），任意阶段短路均闭合产出 `ToolResult` 与 `ToolEndEvent`，最终完成 8 个垂直切片并合入 `main`（`8fb5cbf`）。

---

### 会话 2：Prefix-Cache-First 上下文管理 v2、增量压缩与 TUI 状态重建（`c165235` → `78e7db3`）

1. **75% 增量结构化压缩、滑动窗口降级与上下文入窗界定**
   - **原始 Prompt**：
     > 接下来设计上下文管理以及session持久化。做最简单的压缩，比如上下文窗口到达75%进行压缩，第一次进行结构化压缩，后面的压缩以上一次压缩为基线进行增，删，改，每次压缩与最新的用户消息合并，压缩复用已有的前缀缓存，压缩失败时降级为滑动窗口移除窗口中最早消息直到低水位；能在tui中创建或选择session窗口，并根据entry重建上下文与状态；关于上下文窗口放什么这件事，user，assistant，tool result肯定是需要的，你觉得思考块需要吗，或者说其它的一些系统状态变化作为system reminder，以及这些东西是否需要持久化
   - **AI 解决**：
     - 明确 `thought` 不进入 `AssistantMessage` 与后续上下文窗口，仅通过事件流实时展示并写入 `traces.jsonl`；动态系统状态统一封装为 `<system-reminder>` 并持久化到 `UserMessage.reminders`，保证重放字节完全确定。
     - 在 [`session/compaction.py`](../src/smallest_agent/session/compaction.py) 落地 75% 触发的 4 节增量结构化压缩与 50% 低水位 `sliding_window` 降级，并在 [`ui/tui.py`](../src/smallest_agent/ui/tui.py) 与 [`ui/tui_views.py`](../src/smallest_agent/ui/tui_views.py) 实现多会话切换与持久化状态重建。

2. **冻结 `system_prompt`、保护最近 2 轮、冲突演进 `A -> B` 与确定性事实尾部**
   - **原始 Prompt**：
     > 作为append-only的内容，与最近一轮的user消息合并；压缩保护最近两个完整轮次，与压缩块的下一轮的user消息合并；为了保护前缀缓存，每个session的system prompt都是一个frozen 的snapshot，所有动态变化都作为append only的内容追加在尾部；压缩时比如说冲突消解，要能体现变化情况，而不是直接替换，比如说之前是a后面变成了b，要能体现出这个变化的过程，此外压缩对于一些确定性的内容比如说路径由程序提取追加在压缩块的尾部避免失真
   - **AI 解决**：
     - 确立 Prefix-Cache-First 四大不变量（[`docs/context-and-session.md`](context-and-session.md)）：会话创建时冻结 `SessionHeaderEntry.system_prompt`；取消按轮次事后修改旧 `ToolMessage`；压缩强制保留最近 `COMPACTION_PROTECTED_TURNS=2` 个完整原子轮次，在 `revision >= 2` 模板中约束显式保留 `A -> B` 演进；在 [`session/facts.py`](../src/smallest_agent/session/facts.py) 实现 `extract_deterministic_facts()` 从 `ToolMessage.metadata`、路径正则与 `todos.json` 无损提取 `<deterministic_facts>` 附于压缩块尾部。

3. **大内容工具游标自截断、轮次间检查点与模型超窗强制压缩**
   - **原始 Prompt**：
     > 还有我要明确的是对于返回大内容的工具，比如read_docs，内容过多，本身工具结果就要截断，并告知llm发生了截断，被截断的内容如何继续读比如用游标；另外压缩的检查点放在轮次之间，也就是一对user和assistant+tool_result执行完之后；如果模型侧返回窗口过大则进行强制压缩，若强制压缩失败则报错，前端显示可读的报错内容
   - **AI 解决**：
     - [`tools/read_docs.py`](../src/smallest_agent/tools/read_docs.py) 实现 `max_chars=6000` 与 `max_lines` 预算截断，输出 `<line>:<char_offset>` 续读 `cursor`（`list_docs` 同步支持游标分页），配合 `ToolResult.to_llm_content(max_chars)` 一次性兜底。
     - 常规压缩检查严格置于完整 Turn 落盘之后；[`llm/openai_adapter.py`](../src/smallest_agent/llm/openai_adapter.py) 将 400/413/422 超窗错误归一化为 `ProviderError(code="CONTEXT_LENGTH_EXCEEDED")`，[`harness.py`](../src/smallest_agent/harness.py) 执行 1 次禁止滑动窗口降级的强制结构化压缩（保护轮次 `2 -> 1 -> 0`）并重试；仍失败则经 [`ui/errors.py`](../src/smallest_agent/ui/errors.py) 输出可读中文报错 `CONTEXT_OVERFLOW_COMPACTION_FAILED`。

4. **代码审查后的根因修复**
   - **原始 Prompt**：
     > 找到根因进行修复，不要只是在旁边打补丁
   - **AI 解决**：
     - 在 `0a335a8` 对齐 `compact_window()` 与 `force_compact_on_overflow()` 的压缩前后 Token 校准口径（`_scale_post_compaction_tokens()`），消除 Provider 实测与本地启发式尺度错配导致的误判；合并消除 `reminders` 双处重复组装与跨模块私有导入，并补齐回归测试后合入 `main`（`78e7db3`）。

---

### 会话 3：最小异常边界加固与仓库结构整理（`e8f7e96` → `1060ca7`）

1. **最小基础异常处理边界**
   - **原始 Prompt**：
     > 接下来进行健壮性设计，只需要有最基本的异常处理就行
   - **AI 解决**：
     - 在现有 5 层边界补齐最小异常隔离（`e8f7e96` / `49affed`）：`run_loop()` 将意外流异常收敛为 `INTERNAL_ERROR`，权限策略异常 fail-closed 为 `PERMISSION_DENIED`；`SessionStore` 与 `Tracer` 跳过损坏 JSONL 行并容忍写入 `OSError`；`TurnStream` 隔离非关键记忆/压缩钩子异常并确保持久化失败时安全释放会话锁；UI 层统一通过 `error_info_from_exception()` 展示可读提示，新增 [`tests/test_robustness.py`](../tests/test_robustness.py)。

2. **大文件功能拆分、层级扁平与文档清洗**
   - **原始 Prompt**：
     > 进行仓库整理，主要针对大文件功能拆分、文件层级扁平、文档清洗
   - **AI 解决**：
     - 保持最多 1 层子包深度，将超大模块拆分为单职责扁平兄弟文件并保留向后兼容重导出（`1060ca7`）：`session/context.py` 拆为 `tokens.py` / `facts.py` / `reminders.py` / `compaction.py` / `context.py`；`runtime/loop.py` 拆出 `tool_pipeline.py`；`harness.py` 拆出 `turn_stream.py`；`ui/` 抽出 `tui_views.py` 并收口 `errors.py`；将 `docs/design/*.md` 扁平化移至 `docs/` 并清理过期内容。

3. **需求覆盖度核查**
   - **原始 Prompt**：
     > 检查一下现在的项目是否有完全覆盖assignment
   - **AI 解决**：
     - 逐项核查代码、测试与文档对核心 4 步循环、9 个工具、多 Session 隔离、上下文管理与压缩、异常处理、Trace 与离线测试的覆盖情况，确认全部核心功能已就绪，并定位后续需补齐的记忆阈值与配置体验。

---

### 会话 4：`memory.md` 阈值召回、`asa` 命令入口、多模型切换与 TUI 符号输入修复（`3dd6987` → `cc22ad6`）

1. **工具入参容错与自愈提示核查**
   - **原始 Prompt**：
     > 现在的工具模块，比如说调weather工具，如果传入了一个不支持的城市名，比如BeiJing写成北京，或者填入根本不存在的城市，能抛出又用的错误提示给agent吗
   - **AI 解决**：
     - 核查 [`tools/weather.py`](../src/smallest_agent/tools/weather.py) 实现：中英文与大小写别名（如 `北京` / `BeiJing`）通过 `_CITY_ALIASES` 直接命中；不存在的城市返回 `ToolExecutionError(code="NOT_FOUND")`，并在 `hint` 中列出全部支持城市供 LLM 自愈重试。

2. **审视记忆机制并定调 `memory.md` 独立存储 + 阈值召回**
   - **原始 Prompt**：
     > 那现在的记忆机制是怎么样的，提交内容中说要memory 的召回时机与放置方式说明，但是要求中又没有说要实现记忆功能
     >
     > 也就是说现在的记忆是，在每轮结束或者压缩之前根据确定规则抽取记忆写入文件中，在每次上下文组装时召回，放在systemreminder中，但是没有记忆的整理机制，或者召回阈值（强制top-k）
     >
     > 我们做一些微调，记忆不放在entry中作为memoryentry，而是落在一个memory.md文件中，可以供用户修改；召回需要设置一个阈值，宁缺毋滥
     >
     > 因为现在只是开发版本，直接把memoryentry去掉就行，不用考虑兼容问题
   - **AI 解决**：
     - 彻底移除 `MemoryEntry` 契约，新增不可变 `MemoryItem`，将记忆独立保存到按会话隔离、支持人工编辑的 `<cwd>/.smallest-agent/sessions/<session_id>/memory.md`（`3dd6987`）。
     - 在 [`session/memory.py`](../src/smallest_agent/session/memory.py) 实现去噪分词与关键词重合系数阈值评分（默认 `MEMORY_RECALL_MIN_SCORE=0.25`、`MEMORY_RECALL_TOP_K=5`，未达阈值返回 `[]`），仅提取含线索词的用户输入并原子追加（详见 [`docs/context-and-session.md`](context-and-session.md) 第 6 节）。

3. **统一 `asa` 命令入口与新用户配置界面**
   - **原始 Prompt**：
     > 接下来是运行方式，我希望能通过一个命令行asa来启动这个agent，就行deepseek harness，通过dsh web来启动一样；同时这个agent提供一个配置界面，能够配置自己的api key，对于新用户，先进行配置来初始化
   - **AI 解决**：
     - 在 [`pyproject.toml`](../pyproject.toml) 与 [`ui/asa.py`](../src/smallest_agent/ui/asa.py) 新增统一入口 `asa`（支持 `tui` / `cli` / `config`，保留原兼容别名）；在 [`config.py`](../src/smallest_agent/config.py)、[`ui/config_tui.py`](../src/smallest_agent/ui/config_tui.py) 与 [`ui/config_cli.py`](../src/smallest_agent/ui/config_cli.py) 实现 `~/.smallest-agent/config.env` 原子持久化、OpenAI/DeepSeek/Custom 快捷预设、密钥掩码输入、新用户首启自动引导与 `AgentHarness.reload_config()` 热重载（`a089a51`）。

4. **排查模型身份幻觉，新增多模型切换与系统提示词修复**
   - **原始 Prompt**：
     > 现在我配置的是什么模型
     >
     > 如果用户配置了多个模型，我希望用户能够进行更换；同时修复一下系统提示词，参考哪些通用agent在此基础上修改就行
   - **AI 解决**：
     - 通过 `asa config --show` 排查确认当前生效模型为环境变量配置的 `deepseek-chat`，定位原因为旧版 `DEFAULT_SYSTEM_PROMPT` 未约束模型身份导致模型自由猜测（实测误自称 Claude）。
     - 新增 `~/.smallest-agent/models.json` 多模型 `ModelProfile` 持久化与 `asa models` / `--profile` / CLI `/model` / TUI `F2`（[`ui/models_tui.py`](../src/smallest_agent/ui/models_tui.py)）即时热切换，并升级 [`harness.py`](../src/smallest_agent/harness.py) 的 `DEFAULT_SYSTEM_PROMPT`（禁止猜测厂商/模型身份、强调工具事实依据与安静遵循 `<system-reminder>`）（`cc22ad6`）。

5. **排查并彻底修复 Windows Terminal + Textual 无法输入 `+-*/` 符号 Bug**
   - **原始 Prompt**：
     > 为什么我无法输入+-*/这些符号
     >
     > 彻底修复
   - **AI 解决**：
     - 实测复现并定位为 Textual 8.2.8 在 Windows Terminal 下开启 Kitty 键盘协议（`\x1b[>1u`）后的按键解析缺陷：小键盘与部分符号键（如 `add`、`subtract`、`multiply`、`divide`、`decimal`、`equal`）的 `Key.character` 为 `None`。
     - 在 [`ui/tui_views.py`](../src/smallest_agent/ui/tui_views.py) 实现 `resolve_missing_printable_char()` 与 `AgentInput(Input)`，补全缺失的可打印字符映射并应用至 TUI 与配置弹窗输入框，附专项单测覆盖（`cc22ad6`）。

---

## 2. 关键架构决策与取舍

| 决策项 | 选定方案 | 替代方案与放弃原因 |
|---|---|---|
| **Loop 执行模型** | `run_loop()` 作为无状态异步生成器（`AsyncIterator[AgentEvent]`），状态与 I/O 收口至 `AgentHarness` / `TurnStream` | 同步 `while` 循环或带状态的 `Agent` 类：难以支持实时流式渲染、原生异步 Textual UI 与确定性单测注入 |
| **事件与持久事实分离** | 瞬时 `AgentEvent`（成对 `Start`/`End` + `ContextCompactedEvent`）vs append-only `SessionEntry`（`session.jsonl`）vs `TraceRecord`（`traces.jsonl`） | 单一全量覆写 `session.json`：写入非原子、难以同时支撑「UI 仅渲染 user/assistant」与「重启无损重建上下文」 |
| **前缀缓存与记忆放置** | 创建时冻结 `SessionHeaderEntry.system_prompt`；历史字节严格 append-only；记忆存于独立 `memory.md` 并通过阈值召回写入当轮 `UserMessage.reminders`（`<system-reminder>`） | 每轮改写顶层 `system_prompt` 中的 `## Memory` / `## Summary` 或事后修改 3 轮前旧 `ToolMessage`：每轮都会击穿服务端 KV Prefix Cache |
| **协作式取消机制** | `CancelToken`（`asyncio.Event`）+ `loop.py` 内 3 个安全检查点统一收口 | 直接在外部强杀协程任务：容易在 `tool_call` 与 `ToolMessage` 之间留下悬空状态，破坏后续请求协议合法性 |
| **工具并发策略** | 单步内多个 `tool_calls` 默认顺序执行（接口保持 `async`） | 默认 `asyncio.gather` 并发执行：容易打乱事件流确定性并引发同会话 `todos.json` 并发写竞态 |
| **Tool Schema 与大输出** | 9 个扁平原子工具 + 注册期静态 Schema 守卫 + `read_docs`/`list_docs` 游标分页截断 + `to_llm_content(max_chars)` 一次性兜底 | 单一复杂枚举参数或仅靠传输层盲截：易触发模型参数幻觉或丢失位置信息，且无法精准游标续读 |
| **思考过程隔离** | `AssistantMessage` 显式不含 `thought`，仅通过流事件实时展示并写入 `traces.jsonl` | 将 `thought` 存进助手消息：会污染后续推理上下文并浪费窗口配额 |

---

## 3. 典型问题排查与解决记录

### 问题 1：`<think>...</think>` 流式切分中的跨分片标签与伪 `<` 字符
- **现象**：流式返回的增量文本可能把 `<think>` 或 `</think>` 拆在相邻两个 chunk 中，而正文中的数学比较（如 `a < b`）也包含 `<`，整段缓冲会阻塞实时输出，直接放行则会漏出标签碎片。
- **解决**：在 [`src/smallest_agent/llm/think_parser.py`](../src/smallest_agent/llm/think_parser.py) 实现两状态有限状态机（`NORMAL` / `IN_THINK`），仅保留与目标标签前缀匹配的尾部切片（最多 `len(tag) - 1` 字符），一旦后续字符分歧立即放行正文；流结束或取消时调用 `flush()` 清空尾部缓冲确保零丢字。
- **验证**：[`tests/test_think_parser.py`](../tests/test_think_parser.py)。

### 问题 2：OpenAI 流式请求重试导致 UI 重复吐字与超窗信号识别
- **现象**：若依赖 `openai` SDK 默认重试，当流已吐出部分文本后断流或超时会导致前端重复吐字；而上下文超限错误（400/413/422）若被当成普通错误直接报错，会中断本可压缩恢复的长会话。
- **解决**：在 [`src/smallest_agent/llm/openai_adapter.py`](../src/smallest_agent/llm/openai_adapter.py) 显式设置 `max_retries=0`，仅在 `yielded_any=False`（首包前）且为可重试异常（429/5xx/超时/连接异常）时做指数退避重试；流中故障抛出 `ProviderError(retryable=False, partial=True)`；上下文超限统一归一化为 `ProviderError(code="CONTEXT_LENGTH_EXCEEDED", retryable=False)` 交由 [`harness.py`](../src/smallest_agent/harness.py) 执行单次强制结构化压缩恢复。
- **验证**：[`tests/test_openai_adapter.py`](../tests/test_openai_adapter.py)、[`tests/test_overflow_and_errors.py`](../tests/test_overflow_and_errors.py)。

### 问题 3：单步多工具执行中途被取消时协议序列断裂
- **现象**：模型在同一步返回 `[tc1, tc2, tc3]` 且执行到 `tc2` 时用户取消，若直接退出循环会导致持久化历史中 `tool_calls` 与 `ToolMessage` 数量不配对，下轮请求被服务端拒绝。
- **解决**：在 [`src/smallest_agent/runtime/loop.py`](../src/smallest_agent/runtime/loop.py) 与 [`src/smallest_agent/runtime/tool_pipeline.py`](../src/smallest_agent/runtime/tool_pipeline.py) 中竞争 `CancelToken`：取消正在执行的 `tc2` 后，调用 `reconcile_interrupted_tool_calls()` 为 `tc2` 及未启动的 `tc3` 统一构造 `ToolResult(ok=False, output="", error_code="INTERRUPTED", error="用户中断", interrupted=True)`（未启动工具 `skipped=True` 且不发 `ToolStartEvent`）；[`harness.py`](../src/smallest_agent/harness.py) 仅在 `StepEndEvent`（非 `error` 步）且通过 `validate_protocol_sequence()` 校验后才批量落盘该步消息。
- **验证**：[`tests/test_loop_slice2.py`](../tests/test_loop_slice2.py)、[`tests/test_session_and_harness.py`](../tests/test_session_and_harness.py)。

### 问题 4：动态历史裁剪击穿 KV Prefix Cache 与压缩后细节失真
- **现象**：旧方案把动态召回记忆和摘要塞入顶层 `system_prompt`，并按轮次距离事后改写 3 轮前旧 `ToolMessage` 正文，导致每轮前缀字节变化；同时宽行文档可能触发下游盲截，LLM 压缩摘要也容易丢失精确路径、行号与待办状态。
- **解决**：
  - [`session/store.py`](../src/smallest_agent/session/store.py) 在会话创建时冻结 `SessionHeaderEntry.system_prompt`；
  - [`tools/read_docs.py`](../src/smallest_agent/tools/read_docs.py) 在工具层以 `max_chars` / `max_lines` / `cursor` 预算截断并输出续读游标，配合 `ToolResult.to_llm_content(max_chars)` 一次性兜底；
  - [`session/compaction.py`](../src/smallest_agent/session/compaction.py) 与 [`session/facts.py`](../src/smallest_agent/session/facts.py) 在轮次间 75% 触发时复用热前缀生成 4 节增量摘要（保留 `A -> B` 演变）并附加程序提取的 `<deterministic_facts>`；常规压缩失败时按原子轮次降级至 50% `sliding_window`；
  - [`session/memory.py`](../src/smallest_agent/session/memory.py) 与 [`session/reminders.py`](../src/smallest_agent/session/reminders.py) 将阈值召回的 `MemoryItem`（来源 `memory.md`）与动态状态提醒写入当轮 `UserMessage.reminders`，兼顾缓存不变性与抗压缩语义。
- **验证**：[`tests/test_read_docs_cursor.py`](../tests/test_read_docs_cursor.py)、[`tests/test_compaction_v2.py`](../tests/test_compaction_v2.py)、[`tests/test_context_and_memory.py`](../tests/test_context_and_memory.py)。

### 问题 5：工具安全边界、坏行容错与多会话并发隔离
- **现象**：数学求值禁用 `eval`；文档读取需拦截路径穿越与敏感目录；多会话并发不能写串 `todos.json` 或 `session.jsonl`；磁盘残留损坏 JSONL 行或非关键辅助钩子异常不应导致整个会话不可用。
- **解决**：[`calculator.py`](../src/smallest_agent/tools/calculator.py) 采用 `ast.parse` 白名单求值；[`read_docs.py`](../src/smallest_agent/tools/read_docs.py) 强制 `cwd` 边界检查并跳过 `.git`/`.venv`/`.smallest-agent`/`.env`（保留 `.env.example`）；[`todo.py`](../src/smallest_agent/tools/todo.py) 按 `session_id` 隔离存储并加锁；[`session/store.py`](../src/smallest_agent/session/store.py) 与 [`runtime/tracer.py`](../src/smallest_agent/runtime/tracer.py) 跳过损坏 JSONL 行并容忍 Tracer 写入 `OSError`；[`harness.py`](../src/smallest_agent/harness.py) 为每个 `session_id` 持有独立 `asyncio.Lock` 并在异常路径或 [`driver.py`](../src/smallest_agent/driver.py) `TurnStream.aclose()` 时确保锁释放与步骤完整收敛。
- **验证**：[`tests/test_calculator.py`](../tests/test_calculator.py)、[`tests/test_tools_slice3.py`](../tests/test_tools_slice3.py)、[`tests/test_robustness.py`](../tests/test_robustness.py)。

### 问题 6：超窗强制压缩 Token 尺度错配与 `reminders` 重复装配
- **现象**：真实 Provider 返回超窗时，本地启发式估算可能高于实测 Token，导致 `compact_window()` / `force_compact_on_overflow()` 误判压缩收益不足；同时多处入口分别组装 `reminders` 易造成状态漂移。
- **解决**：在 [`session/context.py`](../src/smallest_agent/session/context.py) 统一压缩前后校准口径（`_scale_post_compaction_tokens()`），在 `context_overflow` 下追加 `raw_after < estimated_before` 校验；将 `<system-reminder>` 组装逻辑收敛至单一路径（`0a335a8`）。
- **验证**：[`tests/test_compaction_v2.py`](../tests/test_compaction_v2.py)、[`tests/test_overflow_and_errors.py`](../tests/test_overflow_and_errors.py)。

### 问题 7：Windows Terminal + Textual Kitty 键盘协议导致无法输入 `+-*/`
- **现象**：Textual 8.2.8 在 Windows Terminal 下默认启用 Kitty 键盘协议，按下小键盘或部分符号键（`add`/`subtract`/`multiply`/`divide`/`decimal`/`equal`）时 `Key.character` 为 `None`，导致 TUI 输入框无法输入运算符号。
- **解决**：在 [`src/smallest_agent/ui/tui_views.py`](../src/smallest_agent/ui/tui_views.py) 新增 `resolve_missing_printable_char()` 与 `AgentInput(Input)`，补齐未带 `character` 的符号与小键盘字符映射，并应用于 TUI 聊天框与配置弹窗输入框（`cc22ad6`）。
- **验证**：[`tests/test_config_and_asa.py`](../tests/test_config_and_asa.py)。

---

## 4. 校验状态（离线全量基线）

- **离线自动化测试（`uv run pytest -q`）**：**`195 passed, 1 skipped`**（[`tests/test_live_smoke.py`](../tests/test_live_smoke.py) 在未传入 `-m live` 时默认跳过）。
- **真机冒烟测试（`uv run pytest -m live -v`）**：需显式启用 `-m live` 并配置有效 `OPENAI_API_KEY`。
