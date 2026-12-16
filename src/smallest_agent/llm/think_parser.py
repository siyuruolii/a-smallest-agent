"""Streaming <think>...</think> finite-state parser."""

from __future__ import annotations

from typing import Literal

from smallest_agent.types import TextDelta, ThinkingDelta

ThinkState = Literal["NORMAL", "IN_THINK"]

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"


def _longest_tag_prefix_suffix(text: str, tag: str) -> int:
    """Return length of longest non-empty suffix of `text` that is a strict prefix of `tag`."""
    max_len = min(len(text), len(tag) - 1)
    for size in range(max_len, 0, -1):
        if text.endswith(tag[:size]):
            return size
    return 0


class ThinkStreamParser:
    """Two-state streaming parser splitting `<think>...</think>` blocks from text deltas."""

    def __init__(self) -> None:
        self._state: ThinkState = "NORMAL"
        self._pending: str = ""
        self._trim_leading_newlines: bool = False

    @property
    def state(self) -> ThinkState:
        """Current parser state (`NORMAL` or `IN_THINK`)."""
        return self._state

    @property
    def pending(self) -> str:
        """Trailing partial-tag prefix buffer (at most `len(tag) - 1` chars)."""
        return self._pending

    def _make_delta(self, text: str, state: ThinkState) -> ThinkingDelta | TextDelta:
        if state == "IN_THINK":
            return ThinkingDelta(delta=text)
        return TextDelta(delta=text)

    def feed(self, chunk: str) -> list[ThinkingDelta | TextDelta]:
        """Consume a text chunk and emit non-empty `ThinkingDelta` / `TextDelta` events."""
        if not chunk:
            return []

        events: list[ThinkingDelta | TextDelta] = []
        buf = self._pending + chunk
        self._pending = ""

        while buf:
            if self._state == "NORMAL" and self._trim_leading_newlines:
                buf = buf.lstrip("\r\n")
                if not buf:
                    break
                self._trim_leading_newlines = False

            tag = _OPEN_TAG if self._state == "NORMAL" else _CLOSE_TAG
            idx = buf.find(tag)
            if idx != -1:
                if idx > 0:
                    events.append(self._make_delta(buf[:idx], self._state))
                buf = buf[idx + len(tag) :]
                if self._state == "NORMAL":
                    self._state = "IN_THINK"
                else:
                    self._state = "NORMAL"
                    self._trim_leading_newlines = True
                continue

            prefix_len = _longest_tag_prefix_suffix(buf, tag)
            emit_len = len(buf) - prefix_len
            if emit_len > 0:
                events.append(self._make_delta(buf[:emit_len], self._state))
            self._pending = buf[emit_len:]
            break

        return events

    def flush(self) -> list[ThinkingDelta | TextDelta]:
        """Flush any buffered partial-tag tail in the active state without losing characters."""
        self._trim_leading_newlines = False
        if not self._pending:
            return []
        tail = self._pending
        self._pending = ""
        return [self._make_delta(tail, self._state)]
