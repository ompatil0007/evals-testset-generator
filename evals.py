"""Evals: build a regression test set from production logs, then score runs.

Pipeline: logs (JSONL) -> dedupe/cluster -> stratified sample -> labelled
cases -> run a candidate system -> exact/contains/keyword scoring + report.
Offline and dependency-free; log fixtures here are synthetic and labelled.
"""
from __future__ import annotations
import hashlib, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

def load_logs(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows

def normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

def dedupe(logs: list[dict]) -> list[dict]:
    seen, out = set(), []
    for row in logs:
        key = hashlib.sha256(normalise(row["prompt"]).encode()).hexdigest()
        if key not in seen:
            seen.add(key); out.append(row)
    return out

def build_testset(logs: list[dict], size: int = 50, seed: int = 42) -> list[dict]:
    """Stratified by `category` so rare intents are not drowned out."""
    unique = dedupe([r for r in logs if r.get("prompt") and r.get("expected")])
    by_cat: dict[str, list] = defaultdict(list)
    for row in unique:
        by_cat[row.get("category", "general")].append(row)
    rng = random.Random(seed)
    for rows in by_cat.values():
        rng.shuffle(rows)
    cases, cats = [], sorted(by_cat)
    while len(cases) < size and any(by_cat[c] for c in cats):  # round-robin strata
        for c in cats:
            if by_cat[c] and len(cases) < size:
                row = by_cat[c].pop()
                cases.append({"id": f"case-{len(cases)+1:03d}", "prompt": row["prompt"],
                              "expected": row["expected"], "category": c,
                              "source": row.get("source", "synthetic-log")})
    return cases

def score_case(case: dict, output: str) -> dict:
    expected, out = normalise(case["expected"]), normalise(output)
    exact = expected == out
    contains = expected in out
    exp_tokens, out_tokens = set(expected.split()), set(out.split())
    keyword = len(exp_tokens & out_tokens) / max(1, len(exp_tokens))
    return {"id": case["id"], "category": case["category"], "exact": exact,
            "contains": contains, "keyword_recall": round(keyword, 4),
            "passed": bool(exact or contains or keyword >= 0.8)}

def evaluate(cases: list[dict], system) -> dict:
    results = [score_case(c, system(c["prompt"])) for c in cases]
    by_cat: dict[str, list] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["passed"])
    return {
        "total": len(results),
        "passed": sum(r["passed"] for r in results),
        "pass_rate": round(sum(r["passed"] for r in results) / max(1, len(results)), 4),
        "by_category": {c: round(sum(v) / len(v), 4) for c, v in sorted(by_cat.items())},
        "failures": [r["id"] for r in results if not r["passed"]],
        "results": results,
    }

SYNTHETIC_LOGS = [  # labelled synthetic fixtures, not real user data
    {"prompt": "Refund kab milega?", "expected": "7 working days", "category": "refund"},
    {"prompt": "refund kab milega", "expected": "7 working days", "category": "refund"},
    {"prompt": "Delivery time?", "expected": "3 to 5 days", "category": "shipping"},
    {"prompt": "Warranty period?", "expected": "1 year warranty", "category": "warranty"},
    {"prompt": "Track my order", "expected": "tracking on WhatsApp", "category": "shipping"},
]

def demo() -> None:
    cases = build_testset(SYNTHETIC_LOGS, size=10)
    answers = {c["prompt"]: c["expected"] for c in cases}
    report = evaluate(cases, lambda p: answers.get(p, "unknown"))
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))

if __name__ == "__main__":
    demo()
