"""Score `hf find` retrieval against a fixed query set.

Every expected id in ``queries.jsonl`` was verified present in the index (via
``/lookup``) when the set was written — a target the corpus does not contain can
never be recalled, and would quietly cap the score. Re-verify with ``--verify``
if the corpus is rebuilt.

WHAT THIS MEASURES, AND WHAT IT DOES NOT
----------------------------------------
Recall here is agreement with a hand-picked expected list, NOT result quality.
The expected repos were chosen because they are canonical, so any change that
favours canonical repos scores well by construction. Two concrete failures seen
in practice:

* A popularity prior scored +0.07 mean recall on this set and looked like a clear
  win. A blind judge A/B over unseen queries then split by domain — mainstream
  14-2 for the prior, niche/GLAM 3-5 against it. The prior ships disabled.
* Raising EMB_DIM 256 -> 1024 scored -0.11 mean recall and looked like a clear
  loss. Inspection showed the biggest "regression" (ui-detection, 1.00 -> 0.00)
  was this set marking a BETTER list as a total failure: 1024-d returned
  biglab/webui-350k-elements and YashJain/UI-Elements-Detection-Dataset, more
  literally on-query than the Voxel51/rico that happened to be the only expected
  id. A blind A/B then found no significant difference (14-10, p=0.54).

So: use this as a regression tripwire for correctness changes (did a result set
shrink, did a known repo vanish, did the zero-download rate move), where the
expected list is not load-bearing. For anything that reorders results, the
arbiter is a blind A/B on queries outside this set — see the popularity-prior
note in hub-search-api/app.py. Do not ship a ranking change on this number alone.

Usage:
    uv run eval/run_eval.py                  # score, human table
    uv run eval/run_eval.py --json out.json  # also save for a before/after diff
    uv run eval/run_eval.py --baseline b.json  # diff against a saved run
    uv run eval/run_eval.py --verify         # check expected ids are in the index
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hf_find import client

QUERIES = Path(__file__).parent / "queries.jsonl"


def load_queries() -> list[dict[str, Any]]:
    with QUERIES.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run_one(q: dict[str, Any]) -> dict[str, Any]:
    filters = q.get("filters", {})
    items = client.search(q["kind"], q["query"], k=q.get("k", 10), **filters)
    id_key = "dataset_id" if q["kind"] == "datasets" else "model_id"
    returned = [it.get(id_key, "") for it in items]

    expect = q.get("expect", [])
    hits = [e for e in expect if e in returned]
    # Rank of the first expected id (1-indexed); None when nothing landed.
    first_rank = next((i + 1 for i, r in enumerate(returned) if r in expect), None)

    return {
        "id": q["id"],
        "query": q["query"],
        "kind": q["kind"],
        "filters": filters,
        "n_returned": len(returned),
        "k": q.get("k", 10),
        "expect": expect,
        "hits": hits,
        "misses": [e for e in expect if e not in returned],
        "recall": (len(hits) / len(expect)) if expect else None,
        "first_rank": first_rank,
        "returned": returned,
        # Ranking-health signals, independent of the expectation list.
        "top_similarity": items[0].get("similarity") if items else None,
        "zero_download_slots": sum(1 for it in items if not it.get("downloads")),
        "missing_license": sum(1 for it in items if not it.get("license")),
    }


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r["recall"] is not None]
    total_slots = sum(r["n_returned"] for r in results)
    return {
        "mean_recall": sum(r["recall"] for r in scored) / len(scored) if scored else 0.0,
        "queries_with_zero_hits": sum(1 for r in scored if not r["hits"]),
        "n_scored": len(scored),
        # Fraction of all returned slots spent on repos nobody has downloaded.
        "zero_download_rate": (sum(r["zero_download_slots"] for r in results) / total_slots if total_slots else 0.0),
        "short_result_sets": [r["id"] for r in results if r["n_returned"] < r["k"]],
    }


def verify(results: list[dict[str, Any]]) -> int:
    """Confirm every expected id is actually in the index."""
    missing: list[tuple[str, str]] = []
    errors: list[str] = []
    for q in load_queries():
        for repo in q.get("expect", []):
            try:
                resolved = client.lookup(repo)
            except client.SearchError as e:
                if e.not_found:
                    missing.append((q["id"], repo))
                else:
                    errors.append(f"{q['id']}: {repo}: {e.message}")
                continue
            if resolved is None:
                errors.append(
                    f"{q['id']}: {repo}: lookup returned no type — "
                    "the backend has no /lookup route (older deployment), so expected ids cannot be verified"
                )
    if errors:
        print("VERIFY FAILED — expected ids could not be checked against the index:")
        for err in errors:
            print(f"  {err}")
        return 1
    if missing:
        print("EXPECTED IDS NOT IN INDEX (these cap recall at < 1.0):")
        for qid, repo in missing:
            print(f"  {qid:<22} {repo}")
        return 1
    print("All expected ids present in the index.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, help="Write full results here.")
    ap.add_argument("--baseline", type=Path, help="Diff recall against a saved run.")
    ap.add_argument("--verify", action="store_true", help="Check expected ids are indexed.")
    args = ap.parse_args()

    if args.verify:
        return verify([])

    results = [run_one(q) for q in load_queries()]
    summary = summarise(results)

    base = {}
    if args.baseline and args.baseline.exists():
        base = {r["id"]: r for r in json.loads(args.baseline.read_text())["results"]}

    print(f"{'query':<24} {'recall':>8} {'rank':>5} {'0-dl':>5}  {'delta':>6}  misses")
    print("-" * 100)
    for r in results:
        rec = "  -  " if r["recall"] is None else f"{r['recall']:.2f}"
        rank = r["first_rank"] or "-"
        delta = ""
        if base and r["id"] in base and r["recall"] is not None:
            b = base[r["id"]]["recall"]
            if b is not None:
                d = r["recall"] - b
                delta = f"{d:+.2f}" if abs(d) > 1e-9 else "  ="
        short = " ⚠short" if r["n_returned"] < r["k"] else ""
        miss = ", ".join(r["misses"][:3])
        print(f"{r['id']:<24} {rec:>8} {rank:>5} {r['zero_download_slots']:>5}  {delta:>6}  {miss}{short}")

    print("-" * 100)
    print(f"mean recall        {summary['mean_recall']:.3f}   ({summary['n_scored']} scored queries)")
    print(f"zero-hit queries   {summary['queries_with_zero_hits']}")
    print(f"0-download slots   {summary['zero_download_rate']:.1%} of all returned results")
    if summary["short_result_sets"]:
        print(f"short result sets  {', '.join(summary['short_result_sets'])}  (returned < k)")

    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
