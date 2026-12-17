"""Human-readable UI error and compaction event formatting helpers."""

from __future__ import annotations

from smallest_agent.types import (
    CompactionEntry,
    ContextCompactedEvent,
    ErrorInfo,
    ProtocolValidationError,
    ToolEndEvent,
)

_ERROR_EXPLANATIONS: dict[str, str] = {
    "CONTEXT_OVERFLOW_COMPACTION_FAILED": (
        "上下文长度超出模型限制，且强制压缩未能释放足够空间。"
        "请缩短单次输入、分步使用游标读取大文件，或新建 Session 后重试。"
    ),
    "CONTEXT_LENGTH_EXCEEDED": (
        "请求上下文超出模型最大窗口限制，请压缩会话或新建 Session 后重试。"
    ),
    "TIMEOUT": "模型请求超时，请检查网络连接或稍后重试。",
    "RATE_LIMIT": "触发模型接口速率限制（429），请稍后再试或降低请求频率。",
    "AUTHENTICATION_ERROR": (
        "API 密钥认证失败，请运行 `asa config` 更新配置，或检查 `.env` / 环境变量中的 `OPENAI_API_KEY`。"
    ),
    "PERMISSION_DENIED": "模型接口权限不足（403），请检查账号权限或模型配置。",
    "CONNECTION_ERROR": "无法连接到模型服务端，请检查网络、代理或 `OPENAI_BASE_URL` 配置后重试。",
    "SERVER_ERROR": "模型服务端返回内部错误（5xx），请稍后重试。",
    "MISSING_API_KEY": "未配置 API 密钥，请运行 `asa config` 进行配置，或设置 `OPENAI_API_KEY`。",
    "NOT_FOUND": "请求的模型或接口地址不存在（404），请检查 `OPENAI_MODEL` 与 `OPENAI_BASE_URL` 配置。",
    "BAD_REQUEST": "模型请求参数无效，请检查请求内容或模型配置。",
    "UNPROCESSABLE_ENTITY": "模型请求参数校验失败，请检查请求内容或模型配置。",
    "INCOMPLETE_STREAM": "模型响应流意外中断且未正常结束，请重试。",
    "CONFIG_ERROR": "配置参数无效，请运行 `asa config` 检查配置或核对 `.env` / 环境变量。",
    "STORAGE_ERROR": "本地会话存储读写失败，请检查工作区目录权限或磁盘空间。",
    "PROTOCOL_ERROR": "会话历史消息协议不一致，建议新建 Session 后继续。",
    "INTERNAL_ERROR": "运行时发生意外内部错误，请查看日志或重试。",
}


def error_info_from_exception(
    exc: Exception,
    *,
    default_code: str = "INTERNAL_ERROR",
) -> ErrorInfo:
    """Normalize an arbitrary exception into a serializable `ErrorInfo`."""
    if isinstance(exc, ProtocolValidationError):
        code = "PROTOCOL_ERROR"
    elif isinstance(exc, (OSError, UnicodeDecodeError)):
        code = "STORAGE_ERROR"
    else:
        code = default_code
    return ErrorInfo(
        code=code,
        message=str(exc) or type(exc).__name__,
        retryable=False,
    )


def format_user_error(error: ErrorInfo) -> str:
    """Format an `ErrorInfo` into a clear, actionable Chinese user-facing message."""
    raw_msg = " ".join((error.message or "").split())
    if error.code == "CONTEXT_OVERFLOW_COMPACTION_FAILED" and raw_msg.startswith(
        "上下文长度超出模型限制"
    ):
        return raw_msg

    base = _ERROR_EXPLANATIONS.get(error.code)
    if base is None:
        base = f"请求执行失败（{error.code}），请检查配置或稍后重试。"

    if not raw_msg:
        return base
    summary = raw_msg if len(raw_msg) <= 220 else f"{raw_msg[:217]}..."
    return f"{base}（详情：{summary}）"


def format_compaction_inspector_line(event: ContextCompactedEvent) -> str:
    """Format a compact technical summary line for `ContextCompactedEvent`."""
    reason = f" reason={event.fallback_reason}" if event.fallback_reason else ""
    return (
        f"[context_compacted] mode={event.mode} trigger={event.trigger} "
        f"rev={event.revision} turns={event.compacted_turns} "
        f"tokens={event.tokens_before}->{event.tokens_after}{reason}"
    )


def _format_compaction_divider(
    *,
    mode: str,
    revision: int,
    trigger: str,
    compacted_turns: int,
    tokens_before: int,
    tokens_after: int,
    fallback_reason: str | None,
) -> str:
    label = (
        f"structured #{revision}"
        if mode == "structured"
        else f"sliding_window fallback #{revision}"
    )
    reason = f" | {fallback_reason}" if fallback_reason else ""
    return (
        f"--- [Compacted: {label} | trigger={trigger} | "
        f"turns={compacted_turns} | {tokens_before} -> {tokens_after} tokens{reason}] ---"
    )


def format_compaction_chat_divider(event: ContextCompactedEvent) -> str:
    """Format a concise chat-log divider line for `ContextCompactedEvent`."""
    return _format_compaction_divider(
        mode=event.mode,
        revision=event.revision,
        trigger=event.trigger,
        compacted_turns=event.compacted_turns,
        tokens_before=event.tokens_before,
        tokens_after=event.tokens_after,
        fallback_reason=event.fallback_reason,
    )


def format_compaction_entry_chat_divider(entry: CompactionEntry) -> str:
    """Format a concise chat-log divider line for a persisted `CompactionEntry`."""
    return _format_compaction_divider(
        mode=entry.mode,
        revision=entry.revision,
        trigger=entry.trigger,
        compacted_turns=entry.compacted_turns,
        tokens_before=entry.tokens_before,
        tokens_after=entry.tokens_after,
        fallback_reason=entry.fallback_reason,
    )


def format_tool_end_line(
    event: ToolEndEvent,
    *,
    max_preview_chars: int = 160,
) -> str:
    """Format a concise single-line summary for `ToolEndEvent` without trailing newline."""
    if event.skipped:
        status = "skipped"
        detail = event.result.error or "skipped"
    elif event.result.interrupted:
        status = "interrupted"
        detail = event.result.error or "用户中断"
    elif event.result.ok:
        status = "ok"
        preview = event.result.output.replace("\n", " ").strip()
        if max_preview_chars < 4:
            detail = preview[: max(0, max_preview_chars)]
        elif len(preview) <= max_preview_chars:
            detail = preview
        else:
            detail = f"{preview[: max_preview_chars - 3]}..."
    else:
        status = "error"
        detail = event.result.error or event.result.error_code or "failed"
    return f"[tool:end] {event.call.name} [{status}] ({event.duration_ms}ms): {detail}"
