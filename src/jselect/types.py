"""Public records and results. Excerpts always retain their original text."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from dataclasses import field as dc_field
from typing import Any

# Source-reference key holding a passage's --per value. Namespaced so user metadata cannot collide with it.
PER = "jselect:per"


@dataclass(frozen=True)
class Record:
    text: str
    id: str = ""
    source: str = "(records)"
    line: int = 1
    field: str | None = None
    # In a structured field, embedded newlines do not change the file's row location.
    structured: bool = False
    metadata: dict[str, Any] = dc_field(default_factory=dict)


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    sources: list[dict[str, Any]]
    occurrences: int = 1
    retrieval_score: float = 0.0


def merge_passages(passages: list[Passage], *, apart=None) -> list[Passage]:
    """Coalesce identical fitted text while retaining known provenance from each parent.

    `apart(passage)` names what equal texts must not be merged across: a --per value, or the
    indexed parent when sampling. Ordinary selection passes nothing and merges on text alone.
    """
    merged: dict[tuple, Passage] = {}
    for p in passages:
        key = (p.text, apart(p) if apart else None)
        if key not in merged:
            merged[key] = p
            continue
        old = merged[key]
        sources = list(old.sources)
        for ref in p.sources:
            if len(sources) < 5 and ref not in sources:
                sources.append(ref)
        merged[key] = Passage(
            old.id,
            old.text,
            sources,
            old.occurrences + p.occurrences,
            max(old.retrieval_score, p.retrieval_score),
        )
    return list(merged.values())


@dataclass(frozen=True)
class Evidence:
    id: str
    text: str
    sources: list[dict[str, Any]]
    occurrences: int
    relevance: float
    # None under --sample representative, where novelty plays no part in selection.
    novelty: float | None
    reason: str
    # Occurrences of this text that fell in a representative sample; None under the default rule.
    draws: int | None = None


@dataclass
class Selection:
    task: str
    context: str
    items: list[Evidence]
    tokens: int
    token_budget: int
    encoding: str
    stats: dict[str, Any]
    warnings: list[str] = dc_field(default_factory=list)
    schema_version: int = 1
    # Set by select_per: the field, this context's value, and the value's indexed passage counts.
    per: dict[str, Any] | None = None
    # The runtime's provenance record of the semantic scoring (jevkit_runtime.Run): who answered, the
    # questions as sent, calls, tokens, cost and the budget. None when no Jev provider was asked.
    run: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.per is None:
            del data["per"]
        if self.run is None:
            del data["run"]
        for item in data["items"]:
            if item["draws"] is None:
                del item["draws"]
        return data
