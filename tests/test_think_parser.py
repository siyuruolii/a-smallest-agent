"""Offline unit tests for ThinkStreamParser."""

from __future__ import annotations

import random

from smallest_agent.llm.think_parser import ThinkStreamParser
from smallest_agent.types import TextDelta, ThinkingDelta


def _collect(parser: ThinkStreamParser, chunks: list[str]) -> tuple[str, str, list[ThinkingDelta | TextDelta]]:
    events: list[ThinkingDelta | TextDelta] = []
    for chunk in chunks:
        produced = parser.feed(chunk)
        for ev in produced:
            assert ev.delta != ""
        if parser.state == "NORMAL":
            assert len(parser.pending) <= 6
        else:
            assert len(parser.pending) <= 7
        events.extend(produced)

    flushed = parser.flush()
    for ev in flushed:
        assert ev.delta != ""
    assert parser.pending == ""
    events.extend(flushed)

    thought = "".join(ev.delta for ev in events if isinstance(ev, ThinkingDelta))
    text = "".join(ev.delta for ev in events if isinstance(ev, TextDelta))
    return thought, text, events


def test_one_char_splits_and_newline_trimming() -> None:
    raw = "<think>step 1\nstep 2</think>\n\nFinal answer."
    parser = ThinkStreamParser()
    thought, text, events = _collect(parser, list(raw))

    assert thought == "step 1\nstep 2"
    assert text == "Final answer."
    assert all(ev.delta != "" for ev in events)
    assert parser.flush() == []


def test_random_splits_preserve_content_and_buffer_bounds() -> None:
    raw = (
        "Intro\n<think>first <thought> with < and </thi fake</think>\n\r\n"
        "Middle < b\n<think>second block</think>\nEnd"
    )
    rng = random.Random(42)

    for _ in range(30):
        chunks: list[str] = []
        idx = 0
        while idx < len(raw):
            step = rng.randint(1, 5)
            chunks.append(raw[idx : idx + step])
            idx += step

        parser = ThinkStreamParser()
        thought, text, _ = _collect(parser, chunks)
        assert thought == "first <thought> with < and </thi fake" + "second block"
        assert text == "Intro\nMiddle < b\nEnd"


def test_false_positive_less_than_flushes_immediately_on_divergence() -> None:
    parser = ThinkStreamParser()
    assert parser.feed("a ") == [TextDelta(delta="a ")]
    # '<' is a valid prefix of '<think>', so it is buffered briefly.
    assert parser.feed("<") == []
    assert parser.pending == "<"
    # Once ' ' arrives, '< ' diverges from '<think>' and flushes immediately.
    assert parser.feed(" ") == [TextDelta(delta="< ")]
    assert parser.pending == ""
    assert parser.feed("b") == [TextDelta(delta="b")]
    assert parser.flush() == []


def test_double_less_than_before_open_tag() -> None:
    parser = ThinkStreamParser()
    thought, text, _ = _collect(parser, list("a <<think>inner</think>z"))
    assert text == "a <z"
    assert thought == "inner"


def test_multiple_think_blocks_and_chunked_newlines() -> None:
    parser = ThinkStreamParser()
    chunks = [
        "<thi",
        "nk>one</th",
        "ink>",
        "\n",
        "\n",
        "<think>two</think>",
        "\r\n  kept indent",
    ]
    thought, text, _ = _collect(parser, chunks)
    assert thought == "onetwo"
    assert text == "  kept indent"


def test_unclosed_think_flushes_as_thinking_with_zero_loss() -> None:
    parser = ThinkStreamParser()
    chunks = ["<think>partial reasoning", "</thi"]
    thought, text, events = _collect(parser, chunks)

    assert thought == "partial reasoning</thi"
    assert text == ""
    assert all(isinstance(ev, ThinkingDelta) for ev in events)


def test_literal_partial_open_tag_at_eof_flushes_as_text() -> None:
    parser = ThinkStreamParser()
    assert parser.feed("value <thi") == [TextDelta(delta="value ")]
    assert parser.pending == "<thi"
    assert parser.flush() == [TextDelta(delta="<thi")]
    assert parser.pending == ""


def test_empty_chunks_emit_nothing() -> None:
    parser = ThinkStreamParser()
    assert parser.feed("") == []
    assert parser.flush() == []
