"""Render docs/eval_results/*.json into Markdown tables you can paste into docs/evaluation.md.

    python scripts/render_eval_md.py
"""
import json
from pathlib import Path

d = Path(__file__).resolve().parent.parent / "docs" / "eval_results"
for f in sorted(d.glob("*.json")):
    r = json.loads(f.read_text())
    if "rows" not in r:
        continue
    print(f"\n### {f.stem}  (n={r['n_answered']}/{r['n_questions']}, k={r['k']}, judge={r.get('judge', 'n/a')})\n")
    if "metrics" in r:
        print("| Metric | Score |\n|---|---|")
        for k, v in r["metrics"].items():
            print(f"| {k} | {v} |")
    print("\n| Latency / cost | mean | median | p95 |\n|---|---|---|---|")
    for k, v in r["latency"].items():
        print(f"| {k} | {v['mean']} | {v['median']} | {v['p95']} |")
    by_model: dict[str, list[dict]] = {}
    for row in r["rows"]:
        by_model.setdefault(row.get("model") or "?", []).append(row)
    print("\n| Model route | n | mean total ms | mean cost $ |\n|---|---|---|---|")
    for m, rows in by_model.items():
        tot = sum(x["total_ms"] for x in rows) / len(rows)
        cs = [x["cost_usd"] for x in rows if x.get("cost_usd") is not None]
        print(f"| {m} | {len(rows)} | {tot:.0f} | {(sum(cs) / len(cs)) if cs else float('nan'):.5f} |")
