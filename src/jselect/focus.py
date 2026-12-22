"""Cut passages into parts, so a task's token budget can go to the parts it needs."""

from __future__ import annotations

import re

from .index import _digest
from .types import Passage

# A part is whole lines or sentences, at least this many characters unless a blank line ends it sooner.
PART = 160
# How many token budgets' worth of passages to read in parts: enough to refill what trimming frees.
REACH = 3
# Earlier evidence shorter than this is not cut out of passages: a stray word could match anywhere.
REPEAT = 40
BOUNDARY = re.compile(r"\n[ \t\r]*\n+|\n|(?<=[.!?])\s+")

Span = tuple[int, int]


def split_parts(text: str, start: int = 0, end: int | None = None, size: int = PART) -> list[Span]:
    """Consecutive (start, end) ranges covering text[start:end], cut only between lines or sentences."""
    end = len(text) if end is None else end
    spans = []
    for match in BOUNDARY.finditer(text, start, end):
        blank = match.group().count("\n") > 1
        if text[start : match.end()].strip() and (blank or match.end() - start >= size):
            spans.append((start, match.end()))
            start = match.end()
    if text[start:end].strip():
        # A short tail joins the part before it.
        if spans and end - start < size // 2:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


def record_key(p: Passage) -> tuple:
    """Which record a passage with one source was cut from."""
    ref = p.sources[0]
    row = ref["line"] if ref.get("structured") else None  # in a text file, `line` moves with the passage
    return (*(ref.get(k) for k in ("source", "record_id", "record_sha256", "json_index")), row)


def repeats(passages: list[Passage], previous: list[str]) -> list[list[Span]]:
    """The ranges of each passage that are evidence already: text an earlier result returned, and the
    overlap between neighbours cut from one record, which stays with the first of them."""
    blocked: list[list[Span]] = [[] for _ in passages]
    known = [text.strip() for text in previous if len(text.strip()) >= REPEAT]
    records: dict[tuple, list[tuple[int, int, int]]] = {}
    for i, p in enumerate(passages):
        for text in known:
            at = p.text.find(text)
            while at >= 0:
                blocked[i].append((at, at + len(text)))
                at = p.text.find(text, at + len(text))
        if len(p.sources) == 1:
            ref = p.sources[0]
            records.setdefault(record_key(p), []).append((ref["start"], ref["end"], i))
    for cuts in records.values():
        reached = 0
        for start, end, i in sorted(cuts):
            if start < reached:
                blocked[i].append((0, min(reached, end) - start))
            reached = max(reached, end)
    return blocked


def open_parts(text: str, blocked: list[Span]) -> list[Span]:
    """The parts of whatever `blocked` leaves of a passage."""
    spans, at = [], 0
    for start, end in [*sorted(blocked), (len(text), len(text))]:
        if start > at:
            spans.extend(split_parts(text, at, start))
        at = max(at, end)
    return spans


def excerpt(p: Passage, start: int, end: int) -> Passage:
    """An exact substring of a passage, with every source reference moved to it."""
    text = p.text[start:end]
    refs = []
    for old in p.sources:
        ref = dict(old)
        ref.update(start=old["start"] + start, end=old["start"] + end)
        if "members" in old:
            ref["members"] = [
                m for m in old["members"] if m["end"] > ref["start"] and m["start"] < ref["end"]
            ]
        if not old.get("structured"):
            ref["line"] += p.text[:start].count("\n")
            ref["end_line"] = ref["line"] + text.rstrip("\n").count("\n")
        refs.append(ref)
    return Passage(_digest(text), text, refs, p.occurrences, p.retrieval_score)


def assemble(passages: list[Passage], chosen: list[tuple[int, Span]]) -> list[tuple[int, Passage]]:
    """Chosen (passage number, span) pairs as excerpts, best passage first, each with its passage's number.

    Spans that touch become one excerpt, including across the cut between two neighbouring passages, whose
    excerpt then refers to the first. Blank lines around an excerpt go; its first line keeps its indentation.
    """
    pieces: list[tuple[int, Passage]] = []
    last = None
    for i, (start, end) in sorted(chosen):
        if last and last[0] == i and last[2] == start:
            start = last[1]
            pieces.pop()
        pieces.append((i, excerpt(passages[i], start, end)))
        last = (i, start, end)
    begins = {
        (record_key(p), p.sources[0]["start"]): n for n, (_, p) in enumerate(pieces) if len(p.sources) == 1
    }
    follows = {}
    for n, (_, p) in enumerate(pieces):
        after = begins.get((record_key(p), p.sources[0]["end"])) if len(p.sources) == 1 else None
        if after is not None:
            follows[n] = after
    result = []
    for n in sorted(set(range(len(pieces))) - set(follows.values())):
        first, p = pieces[n]
        while n in follows:
            n = follows[n]
            number, following = pieces[n]
            first, p = min(first, number), extend(p, following)
        lead = len(p.text) - len(p.text.lstrip())
        start = p.text[:lead].rfind("\n") + 1
        if p.text != passages[first].text:
            p = excerpt(p, start, len(p.text.rstrip()))
        result.append((first, p))
    return sorted(result, key=lambda item: (item[0], item[1].sources[0]["start"]))


def extend(p: Passage, following: Passage) -> Passage:
    """Two excerpts of one record, the second starting where the first ends."""
    ref, after = dict(p.sources[0]), following.sources[0]
    ref.update(end=after["end"], end_line=after["end_line"])
    if "members" in ref:
        ref["members"] = ref["members"] + [m for m in after["members"] if m not in ref["members"]]
    return Passage(
        p.id, p.text + following.text, [ref], p.occurrences, max(p.retrieval_score, following.retrieval_score)
    )
