"""Markdown memory persistence helpers, keyword+threshold recall, and rule extraction."""

from __future__ import annotations

import re
from datetime import datetime
from typing import TYPE_CHECKING

from smallest_agent.types import MemoryItem, TurnResult, utc_now

if TYPE_CHECKING:
    from smallest_agent.session.store import SessionStore

MEMORY_HEADER = "# Session Memory"

_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HEADING_RE = re.compile(r"^#{1,6}\s")
_HR_RE = re.compile(r"^([-*_])(?:\s*\1){2,}\s*$")
_LIST_PREFIX_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_META_WITH_TS_RE = re.compile(r"^\[([^\]|]+?)\s*\|\s*([^\]]+?)\]\s+(.+)$")
_META_NO_TS_RE = re.compile(r"^\[([^\]]+?)\]\s+(.+)$")

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "am",
        "an",
        "and",
        "any",
        "all",
        "are",
        "as",
        "at",
        "be",
        "before",
        "after",
        "but",
        "by",
        "can",
        "could",
        "do",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "him",
        "his",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "me",
        "more",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "please",
        "prefer",
        "prefers",
        "preference",
        "preferences",
        "remember",
        "she",
        "should",
        "so",
        "some",
        "that",
        "the",
        "them",
        "they",
        "this",
        "to",
        "up",
        "us",
        "use",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "also",
        "about",
    }
)

_CJK_STOP_CHARS = "的了在是我你他她它们这那有和与也都就要会把被让给对从到吗呢吧啊呀哦嗯请帮啥哪么嘛着过地得"
_CJK_SPLIT_RE = re.compile(f"[{re.escape(_CJK_STOP_CHARS)}]+")
_CJK_FILLER_BIGRAMS: frozenset[str] = frozenset(
    {
        "记住",
        "以后",
        "偏好",
        "习惯",
        "务必",
        "别忘",
        "忘了",
        "一下",
        "什么",
        "怎么",
        "如何",
        "可以",
        "一个",
        "没有",
        "不要",
        "知道",
        "告诉",
        "回答",
        "问题",
        "帮我",
        "请问",
        "使用",
    }
)

_ZH_MEMORY_CUES: tuple[str, ...] = (
    "记住",
    "偏好",
    "以后",
    "我是",
    "我叫",
    "习惯",
    "别忘了",
    "务必",
)
_EN_MEMORY_CUE_RE = re.compile(
    r"\b(?:remember\w*|prefer\w*|preference\w*|always|from now on|my name is|i am|i'm)\b",
    re.IGNORECASE,
)


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _truncate_memory(text: str, max_chars: int) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3] + "..."


def _extract_keywords(text: str) -> set[str]:
    lowered = text.lower()
    tokens: set[str] = {
        tok
        for tok in _ASCII_WORD_RE.findall(lowered)
        if len(tok) >= 2 and tok not in _EN_STOPWORDS
    }
    for run in _CJK_RUN_RE.findall(lowered):
        for sub in _CJK_SPLIT_RE.split(run):
            if len(sub) < 2:
                continue
            for idx in range(len(sub) - 1):
                bigram = sub[idx : idx + 2]
                if bigram not in _CJK_FILLER_BIGRAMS:
                    tokens.add(bigram)
    return tokens


def _has_user_memory_cue(user_input: str) -> bool:
    if any(cue in user_input for cue in _ZH_MEMORY_CUES):
        return True
    return bool(_EN_MEMORY_CUE_RE.search(user_input))


def format_memory_markdown_line(item: MemoryItem) -> str:
    """Serialize a `MemoryItem` as a single clean Markdown bullet line."""
    cleaned = " ".join(item.content.strip().split())
    if item.timestamp is not None:
        return f"- [{item.source} | {item.timestamp.isoformat()}] {cleaned}"
    if item.source and item.source != "user":
        return f"- [{item.source}] {cleaned}"
    return f"- {cleaned}"


def _parse_iso_timestamp(raw_ts: str) -> datetime | None:
    cleaned = raw_ts.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        return None


def parse_memory_markdown(text: str) -> list[MemoryItem]:
    """Parse human-editable `memory.md` into deduplicated `MemoryItem` records."""
    stripped_comments = _HTML_COMMENT_RE.sub("", text)
    deduped: list[MemoryItem | None] = []
    seen_index: dict[str, int] = {}

    for raw_line in stripped_comments.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _HEADING_RE.match(line) or line == "#" or _HR_RE.match(line):
            continue

        body = _LIST_PREFIX_RE.sub("", line, count=1).strip()
        if not body:
            continue

        source = "user"
        timestamp: datetime | None = None
        content = body

        match_ts = _META_WITH_TS_RE.match(body)
        if match_ts is not None:
            parsed_source = match_ts.group(1).strip() or "user"
            parsed_ts = _parse_iso_timestamp(match_ts.group(2))
            parsed_content = match_ts.group(3).strip()
            if parsed_ts is not None and parsed_content:
                source = parsed_source
                timestamp = parsed_ts
                content = parsed_content
        else:
            match_no_ts = _META_NO_TS_RE.match(body)
            if match_no_ts is not None:
                parsed_source = match_no_ts.group(1).strip() or "user"
                parsed_content = match_no_ts.group(2).strip()
                if parsed_content:
                    source = parsed_source
                    content = parsed_content

        norm = _normalize_text(content)
        if not norm:
            continue
        item = MemoryItem(content=content, source=source, timestamp=timestamp)
        if norm in seen_index:
            deduped[seen_index[norm]] = None
        seen_index[norm] = len(deduped)
        deduped.append(item)

    return [item for item in deduped if item is not None]


class LightweightMemoryManager:
    """Deterministic threshold-gated memory recall and rule-based turn extraction."""

    def __init__(
        self,
        *,
        top_k: int = 5,
        min_score: float = 0.25,
        max_content_chars: int = 280,
    ) -> None:
        if top_k < 0:
            raise ValueError("top_k must be >= 0")
        if min_score <= 0.0 or min_score > 1.0:
            raise ValueError("min_score must be in (0.0, 1.0]")
        if max_content_chars < 20:
            raise ValueError("max_content_chars must be >= 20")
        self.top_k = top_k
        self.min_score = min_score
        self.max_content_chars = max_content_chars

    def recall(
        self,
        session_id: str,
        user_input: str,
        *,
        store: SessionStore,
    ) -> list[MemoryItem]:
        """Load `memory.md` items and return up to `top_k` meeting `min_score`."""
        if self.top_k == 0:
            return []

        memories = store.load_memories(session_id)
        if not memories:
            return []

        query_tokens = _extract_keywords(user_input)
        if not query_tokens:
            return []

        scored: list[tuple[tuple[float, int, int], MemoryItem]] = []
        for idx, item in enumerate(memories):
            mem_tokens = _extract_keywords(item.content)
            if not mem_tokens:
                continue
            matched = query_tokens & mem_tokens
            if not matched:
                continue
            score = len(matched) / min(len(query_tokens), len(mem_tokens))
            if score < self.min_score:
                continue
            scored.append(((score, len(matched), idx), item))

        scored.sort(key=lambda entry: entry[0], reverse=True)
        return [item for _, item in scored[: self.top_k]]

    def record_turn(
        self,
        session_id: str,
        turn_result: TurnResult,
        *,
        user_input: str,
        store: SessionStore,
    ) -> list[MemoryItem]:
        """Extract cue-matched user facts/preferences, deduplicated against `memory.md`."""
        if turn_result.status in ("error", "interrupted"):
            return []

        cleaned_input = " ".join(user_input.strip().split())
        if not cleaned_input or not _has_user_memory_cue(cleaned_input):
            return []

        content = _truncate_memory(cleaned_input, self.max_content_chars)
        norm = _normalize_text(content)
        if not norm:
            return []

        existing = store.load_memories(session_id)
        seen = {_normalize_text(item.content) for item in existing}
        if norm in seen:
            return []

        return [
            MemoryItem(
                content=content,
                source="user_input",
                timestamp=utc_now(),
            )
        ]
