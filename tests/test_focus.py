"""Focusing: a tight budget goes to the useful parts of passages. No paid calls; the provider is a mock."""

import io
import json

import httpx
import pytest

from jselect import Record, select
from jselect.cli import main
from jselect.focus import open_parts, split_parts

FILLER = "The committee met on Tuesday to review the seating plan and the lunch menu for the whole office. "
KEY = (
    "Evidence {}: the export job fails because its token expires before the upload ends, every single time. "
)


class Provider:
    """Scores a passage 0.9, and a part 0.95 if it holds evidence, else 0.05."""

    def __init__(self, part_status=200, cost=0.00001):
        self.cost = cost
        self.whole, self.parts, self.part_status = [], [], part_status

    async def __call__(self, request):
        body = json.loads(request.content)
        state = body["state"]
        focusing = "context" in state
        (self.parts if focusing else self.whole).append(body)
        if focusing and self.part_status != 200:
            return httpx.Response(self.part_status, json={"error": "SECRET"})
        items = state["items"] if focusing else state
        answers = {}
        for qid in body["questions"]:
            text = items[qid.split(".")[0]]
            answers[qid] = {"noul": (0.95 if "Evidence" in text else 0.05) if focusing else 0.9}
        usage = {"input_tokens": 100, "cost": self.cost}
        return httpx.Response(200, json={"answers": answers, "model": "fixture", "usage": usage})


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


def report(n, before=5, after=5):
    return FILLER * before + KEY.format(n) + FILLER * after


def run(data, provider, **options):
    options = {"task": "why exports fail", "tokens": 1500, "encoding": "bytes", "mode": "semantic"} | options
    return select(data, _transport=httpx.MockTransport(provider), **options)


def rows(n=6):
    return [Record(report(i), id=f"r{i}", source="reports") for i in range(n)]


def found(result):
    return sum(f"Evidence {i}:" in result.context for i in range(10))


def assert_exact(result, texts):
    """Every excerpt is the exact text its first reference points at, and the budget holds."""
    assert result.tokens <= result.token_budget
    for item in result.items:
        ref = item.sources[0]
        assert texts[ref["record_id"]][ref["start"] : ref["end"]] == item.text


def test_more_evidence_fits_the_same_budget_when_passages_are_focused():
    whole, focused = run(rows(), Provider(), focus=False), run(rows(), provider := Provider())
    assert found(whole) == 1
    assert found(focused) == 3  # it reads three budgets' worth of passages
    assert_exact(focused, {r.id: r.text for r in rows()})
    assert focused.stats["focus"] and focused.stats["focused_passages"] == len(provider.parts)
    assert focused.run["fields"]["focused_passages"] == len(provider.parts)
    assert not whole.stats["focus"] and whole.stats["focused_passages"] == 0


def test_nothing_is_asked_when_every_relevant_passage_fits_or_is_too_short_to_trim():
    provider = Provider()
    assert [i.text for i in run(rows(2), provider, tokens=9000).items] == [r.text for r in rows(2)]
    run([f"short record number {i}" for i in range(100)], provider, tokens=600)
    assert provider.parts == []


def test_room_left_after_the_best_parts_goes_to_the_rest_of_the_passages():
    result = run(rows(3), Provider(), tokens=2500)
    assert found(result) == 3
    assert result.tokens > 2000


def test_a_follow_up_returns_no_text_it_already_returned():
    first = run(rows(), Provider(), tokens=700)
    second = run(rows(), Provider(), tokens=700, against=first)
    assert first.items and second.items
    for old in first.items:
        assert not any(old.text.strip() in new.text for new in second.items)


def test_the_overlap_between_neighbouring_passages_is_returned_once_and_joined():
    # One long record whose every part is evidence: neighbours must come back as one exact excerpt.
    text = "".join(KEY.format(f"{i:03}") for i in range(45))
    data = [Record(text, id="long", source="reports"), Record(report(1), id="other", source="reports")]
    result = run(data, Provider(), tokens=4600)
    assert_exact(result, {r.id: r.text for r in data})
    assert result.stats["focused_passages"] > 1
    spans = sorted(
        (r["start"], r["end"]) for i in result.items for r in i.sources if r["record_id"] == "long"
    )
    assert max(end - start for start, end in spans) > 1800
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))


def test_grouped_rows_keep_only_the_members_an_excerpt_covers():
    data = [
        {"thread": t, "text": FILLER * 3 + (KEY.format(t) if row == 1 else FILLER)}
        for t in range(5)
        for row in range(3)
    ]
    result = run(data, Provider(), group_by="thread", tokens=1800)
    assert result.stats["focused_passages"]
    for item in result.items:
        ref = item.sources[0]
        assert ref["members"]
        assert all(m["end"] > ref["start"] and m["start"] < ref["end"] for m in ref["members"])


def test_a_failed_focus_returns_whole_passages_and_says_so():
    whole = run(rows(), Provider(), focus=False)
    result = run(rows(), Provider(part_status=402), cache=False)
    assert result.context == whole.context
    assert any("not narrowed" in w and "402" in w for w in result.warnings)
    assert "SECRET" not in json.dumps(result.to_dict())


def test_focus_never_spends_past_the_budget():
    # The scan costs more than its list price, so what is left cannot pay for reading the parts.
    result = run(rows(), provider := Provider(cost=0.03), cache=False, budget=0.05)
    assert provider.parts == [] and result.items
    assert any("raise --budget" in w for w in result.warnings)


def test_max_items_still_caps_the_excerpts():
    assert 0 < len(run(rows(), Provider(), max_items=3).items) <= 3


@pytest.mark.parametrize("options", [{"sample": "representative"}, {"mode": "local"}])
def test_focus_is_refused_where_it_does_not_apply(options):
    with pytest.raises(ValueError, match="--focus"):
        run(rows(), Provider(), focus=True, **options)


def test_cli_can_turn_focus_off(tmp_path):
    path = tmp_path / "reports.jsonl"
    path.write_text("".join(json.dumps({"id": r.id, "text": r.text}) + "\n" for r in rows()))
    argv = ["why exports fail", str(path), "--tokens", "1500", "--encoding", "bytes", "--json"]
    for flags, focus in ([], True), (["--no-focus"], False):
        out = io.StringIO()
        assert main(argv + flags, out=out, err=io.StringIO(), transport=httpx.MockTransport(Provider())) == 0
        assert json.loads(out.getvalue())["stats"]["focus"] is focus


def test_parts_cover_a_passage_and_leave_out_what_is_blocked():
    text = "def f():\n    return 1\n\n" + FILLER * 4 + "\n\n    indented tail that is long enough to stand\n"
    spans = split_parts(text)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
    left = open_parts(text, [(0, 10), (30, 60)])
    assert all(end <= 30 or start >= 60 for start, end in left) and left[0][0] >= 10
