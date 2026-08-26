# Failure-mode bucket table for UYxS Q3+Q7: among questions where the gold
# articles reached the answering context yet the answer is wrong, classify
# each failed question into a primary bucket (mechanical rules, precedence):
#   abstention        - prediction empty, gold nonempty
#   entity_confusion  - a pred row cites a missed gold row's article but
#                       differs on a non-date identity key (firm/role/type)
#   date_misanchor    - a pred row matches a missed gold row on all non-date
#                       identity keys but the date is off by > 7 days
#   incomplete_enum   - partial recall, missed rows' articles in context,
#                       no confusion/date signal
#   other             - anything else (e.g., all rows wrong without signals)
#
# "Retrieval correct" condition:
#   LC-oracle: always (gold chunks fed by construction).
#   RAG/ReAct: all gold articles of the question appear in the deployed-k
#              retrieval context (top-30 of the reranked k=200 cache; ReAct
#              uses its own budget, so we report RAG-conditioned buckets and
#              label ReAct's condition explicitly).
#
# Usage:
#   python bucket_failures.py --paradigm lc
#   python bucket_failures.py --paradigm rag --cache <retrieval_cache_k200.jsonl> --topk 30
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for cand in (HERE.parent / "emnlp_supplementary", HERE / "emnlp_supplementary"):
    if cand.exists():
        ROOT = cand
        sys.path.insert(0, str(cand))
        break

from aggqa.eval.eval_tolerant import (  # noqa: E402
    load_questions, load_predictions, load_config,
    score_one, collect_gt_urls, _matches_with_tolerance, _is_date_field,
    _date_within_tol,
)

PREDS = {
    "lc":    "aggqa/baselines/lc_oracle/predictions/predictions_qwen3_27b.jsonl",
    "rag":   "aggqa/baselines/naive_rag/predictions/predictions_qwen3_27b.jsonl",
    "react": "aggqa/baselines/react/predictions/predictions_qwen3_27b.jsonl",
}

FAMILY = {
    "A.1.1": "filter_project", "A.1.2": "filter_project", "A.2.1": "filter_project",
    "A.3.1": "role_type",
    "B.1.1": "temporal_join", "B.1.2": "temporal_join", "B.1.3": "temporal_join",
    "B.1.4": "temporal_join", "B.1.5": "temporal_join",
    "B.2.1": "ordering", "B.2.2": "ordering",
    "B.3.1": "intersection", "B.3.2": "intersection", "B.3.3": "intersection",
    "B.4.1": "count_group", "B.4.2": "count_group", "B.4.3": "count_group",
    "B.4.4": "count_group",
}


def pred_urls(row):
    return {u for u in (row.get("cited_urls") or []) if u} if isinstance(row, dict) else set()


def load_cache_topk(path, topk):
    """qid -> set of article urls within the deployed top-k of the reranked cache."""
    ctx = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "docs" not in r:
                continue
            urls = set()
            for d in r["docs"][:topk]:
                md = d.get("metadata") or {}
                u = md.get("article_url") or md.get("url") or (md.get("entity") or {}).get("url")
                if u:
                    urls.add(u)
            ctx[r["qid"]] = urls
    return ctx


def classify(q, p, cfg):
    """Return (bucket, family) for a failed list_recall question, or None."""
    idk = cfg.get("identity_keys") or []
    idks = cfg.get("identity_keys_sorted") or []
    gt_rows = q.get("gt") or []
    pred_rows = [r for r in (p.get("answer") or []) if isinstance(r, dict)]

    if not pred_rows:
        return "abstention"

    missed = [g for g in gt_rows
              if not any(_matches_with_tolerance(g, r, idk, idks, 7) for r in pred_rows)]
    if not missed:
        return None

    non_date_keys = [k for k in idk if not _is_date_field(k)]
    date_keys = [k for k in idk if _is_date_field(k)]

    for g in missed:
        gu = collect_gt_urls(g)
        # date_misanchor: non-date keys all match some pred row, date off
        for r in pred_rows:
            if non_date_keys and all(str(g.get(k)) == str(r.get(k)) for k in non_date_keys):
                if date_keys and not all(_date_within_tol(g.get(k), r.get(k), 7) for k in date_keys):
                    return "date_misanchor"
        # entity_confusion: pred row cites this gold row's article, non-date key differs
        for r in pred_rows:
            if gu & pred_urls(r):
                if any(str(g.get(k)) != str(r.get(k)) for k in non_date_keys):
                    return "entity_confusion"
    return "incomplete_enum"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paradigm", choices=list(PREDS), required=True)
    ap.add_argument("--cache", default=None, help="retrieval cache for RAG/ReAct condition")
    ap.add_argument("--topk", type=int, default=30)
    args = ap.parse_args()

    qs = load_questions(str(ROOT / "benchmark/questions/questions.jsonl.gz"))
    cfg_all = load_config(str(ROOT / "benchmark/templates_config.json"))
    preds = load_predictions(str(ROOT / PREDS[args.paradigm]))
    ctx = load_cache_topk(args.cache, args.topk) if args.cache else None

    buckets = Counter()
    by_family = defaultdict(Counter)
    n_condition = 0
    for qid, q in qs.items():
        cfg = cfg_all[q["id"]]
        if cfg.get("scoring") != "list_recall" or not q.get("gt"):
            continue
        p = preds.get(qid)
        if p is None:
            continue
        # retrieval-correct condition
        if ctx is not None:
            gold_urls = set()
            for g in q["gt"]:
                gold_urls |= collect_gt_urls(g)
            if not gold_urls or not gold_urls <= ctx.get(qid, set()):
                continue
        n_condition += 1
        if score_one(q, p, cfg)["recall_no_prov"] >= 1.0:
            continue
        b = classify(q, p, cfg)
        if b:
            buckets[b] += 1
            by_family[FAMILY.get(q["id"], q["id"])][b] += 1

    total_failed = sum(buckets.values())
    print(f"paradigm={args.paradigm} retrieval-correct n={n_condition} failed={total_failed}")
    for b, c in buckets.most_common():
        print(f"  {b:18s} {c:4d}  ({100*c/total_failed:.1f}%)")
    print("\nby family:")
    for fam in sorted(by_family):
        row = ", ".join(f"{b}={c}" for b, c in by_family[fam].most_common())
        print(f"  {fam:15s} {row}")


if __name__ == "__main__":
    main()
