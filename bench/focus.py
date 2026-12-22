"""Does focusing keep more of the evidence people marked, in the same token budget? QASPER, no LLM labels.

Run: uv run python bench/focus.py --questions 200
Each question is asked of the full text of one research paper. Annotators highlighted the sentences that
answer it; a sentence counts as kept only if one returned excerpt contains all of it. Downloads public
data, then makes bounded paid requests (about $0.002 a question).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import statistics
import tarfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import httpx

from jselect import Record, select
from jselect.judge import FOCUS_VERSION, PROMPT_VERSION

ROOT = Path(__file__).resolve().parent
URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"


def dataset(split):
    archive = ROOT / "data" / "qasper-train-dev-v0.3.tgz"
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        response = httpx.get(URL, follow_redirects=True, timeout=60)
        response.raise_for_status()
        archive.write_bytes(response.content)
    raw = archive.read_bytes()
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        papers = json.load(tar.extractfile(f"qasper-{split}-v0.3.json"))
    return papers, hashlib.sha256(raw).hexdigest()


def questions(papers):
    for paper_id, paper in papers.items():
        blocks = [paper["title"], paper["abstract"]]
        for section in paper["full_text"]:
            blocks += [section["section_name"] or "", *section["paragraphs"]]
        text = "\n\n".join(block for block in blocks if block)
        for qa in paper["qas"]:
            marked = {s.strip() for a in qa["answers"] for s in a["answer"]["highlighted_evidence"]}
            # Figures and tables are not in the text, so nothing could return them.
            gold = sorted(s for s in marked if s and s in text)
            if gold:
                yield {"paper": paper_id, "text": text, "task": qa["question"], "gold": gold}


def ask(q, budgets):
    row = {"paper": q["paper"], "task": q["task"], "sentences": len(q["gold"]), "runs": {}}
    for tokens in budgets:
        for name, focus in (("whole", False), ("focused", True)):
            result = select(
                [Record(q["text"], id=q["paper"], source="paper")],
                task=q["task"],
                tokens=tokens,
                mode="semantic",
                focus=focus,
                timeout=40,
            )
            kept = sum(any(s in item.text for item in result.items) for s in q["gold"])
            row["runs"][f"{tokens}-{name}"] = {
                "recall": kept / len(q["gold"]),
                "tokens": result.tokens,
                "excerpts": len(result.items),
                "calls": result.stats["calls"],
                "cost": result.stats["cost"],
                "warnings": result.warnings,
            }
    return row


def interval(differences, rng):
    means = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(2000))
    return [means[49], means[1949]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "train"], default="dev")
    p.add_argument("--questions", type=int, default=200)
    p.add_argument("--seed", type=int, default=1910)
    p.add_argument("--tokens", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    p.add_argument("--jobs", type=int, default=6, help="questions asked at once")
    args = p.parse_args()
    papers, sha = dataset(args.split)
    asked = list(questions(papers))
    asked = random.Random(args.seed).sample(asked, min(args.questions, len(asked)))

    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(partial(ask, budgets=args.tokens), asked))
    rng = random.Random(args.seed)
    summary = {}
    for tokens in args.tokens:
        pairs = [[r["runs"][f"{tokens}-{n}"]["recall"] for n in ("whole", "focused")] for r in rows]
        gains = [focused - whole for whole, focused in pairs]
        summary[tokens] = {
            "whole": statistics.mean(whole for whole, _ in pairs),
            "focused": statistics.mean(focused for _, focused in pairs),
            "gain_95": interval(gains, rng),
            "better": sum(g > 0 for g in gains),
            "worse": sum(g < 0 for g in gains),
            "extra_cost_per_question": statistics.mean(r["runs"][f"{tokens}-focused"]["cost"] for r in rows),
        }
    report = {
        "dataset": URL,
        "sha256": sha,
        "settings": vars(args),
        "prompt_version": PROMPT_VERSION,
        "focus_version": FOCUS_VERSION,
        "cost": sum(run["cost"] for r in rows for run in r["runs"].values()),
        "summary": summary,
        "questions": rows,
    }
    output = ROOT / "out" / f"focus-{args.split}-q{len(rows)}-s{args.seed}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=1))
    print(json.dumps({"output": str(output), "cost": report["cost"], "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
