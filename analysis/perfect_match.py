# Perfect-match (exact set match) variant, responding to N2Sy-W2's
# "report precision or a perfect-match variant for compositional templates".
#
# Definition (same identity keys + +/-7d date tolerance as the paper's scorer):
#   a question is a perfect match iff
#     (a) every GT row is matched by >=1 prediction row  (recall == 1), AND
#     (b) every prediction row matches >=1 GT row        (no extra items).
#   For preserves_order templates (B.2.2): positional match on every GT row
#   and len(pred) == len(gt).
# Incomplete gold can only FAIL condition (b) on real-but-outside-pool items,
# so reported numbers are conservative (lower bounds).
#
# Scope: list-valued templates only (B.1.5 scalar excluded), n=735.
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "emnlp_supplementary"
sys.path.insert(0, str(ROOT))

from aggqa.eval.eval_tolerant import (  # noqa: E402
    load_questions, load_predictions, load_config,
    _matches_with_tolerance, TOLERANCE_DAYS,
)

FAMILY = {}
for t in ["A.1.1", "A.1.2", "A.2.1"]:            FAMILY[t] = "filter_project"
for t in ["A.3.1"]:                              FAMILY[t] = "role_type"
for t in ["B.1.1", "B.1.2", "B.1.3", "B.1.4"]:   FAMILY[t] = "temporal_join"
for t in ["B.2.1", "B.2.2"]:                     FAMILY[t] = "ordering"
for t in ["B.3.1", "B.3.2", "B.3.3"]:            FAMILY[t] = "intersection"
for t in ["B.4.1", "B.4.2", "B.4.3", "B.4.4"]:   FAMILY[t] = "count_group"

PARADIGMS = {
    "LC-oracle": "aggqa/baselines/lc_oracle/predictions/predictions_qwen3_27b.jsonl",
    "RAG":       "aggqa/baselines/naive_rag/predictions/predictions_qwen3_27b.jsonl",
    "ReAct":     "aggqa/baselines/react/predictions/predictions_qwen3_27b.jsonl",
    "GR-local":  "aggqa/baselines/graphrag/predictions/predictions_local.jsonl",
    "GR-global": "aggqa/baselines/graphrag/predictions/predictions_global_final.jsonl",
    "IE->SQL":   "aggqa/baselines/ie_sql/predictions/predictions_qwen3_27b.jsonl",
    "No-context":"aggqa/baselines/no_context/predictions/predictions_qwen3_27b.jsonl",
}


def perfect_match(record, prediction, cfg):
    ik = cfg.get("identity_keys") or []
    iks = cfg.get("identity_keys_sorted") or []
    gt_rows = record.get("gt") or []
    pred_items = prediction.get("answer") or []
    if not isinstance(pred_items, list):
        pred_items = []
    if not gt_rows:
        return len(pred_items) == 0
    if cfg.get("preserves_order"):
        if len(pred_items) != len(gt_rows):
            return False
        return all(
            _matches_with_tolerance(g, p, ik, iks, TOLERANCE_DAYS)
            for g, p in zip(gt_rows, pred_items)
        )
    gt_ok = all(
        any(_matches_with_tolerance(g, p, ik, iks, TOLERANCE_DAYS) for p in pred_items)
        for g in gt_rows
    )
    pred_ok = all(
        any(_matches_with_tolerance(g, p, ik, iks, TOLERANCE_DAYS) for g in gt_rows)
        for p in pred_items
    )
    return gt_ok and pred_ok


def main():
    qs = load_questions(str(ROOT / "benchmark/questions/questions.jsonl.gz"))
    cfg_all = load_config(str(ROOT / "benchmark/templates_config.json"))
    rows = []
    for name, rel in PARADIGMS.items():
        preds = load_predictions(str(ROOT / rel))
        fam = defaultdict(lambda: [0, 0])   # family -> [pm, n]
        tpl = defaultdict(lambda: [0, 0])   # template -> [pm, n]
        for qid, q in qs.items():
            tid = q.get("id")
            if tid not in FAMILY:
                continue
            cfg = cfg_all[tid]
            if cfg.get("scoring") != "list_recall":
                continue
            p = preds.get(qid) or {"answer": []}
            pm = perfect_match(q, p, cfg)
            for d, key in ((fam, FAMILY[tid]), (tpl, tid), (fam, "ALL")):
                d[key][0] += int(pm)
                d[key][1] += 1
        rows.append((name, fam, tpl))

    fams = ["filter_project", "role_type", "temporal_join", "ordering",
            "intersection", "count_group", "ALL"]
    print("Perfect-match rate (%), list-valued templates, tolerant identity rules")
    print(f"{'paradigm':<11}" + "".join(f"{f:>16}" for f in fams))
    for name, fam, _ in rows:
        cells = "".join(
            f"{100*fam[f][0]/fam[f][1]:>15.1f}%" if fam[f][1] else f"{'-':>16}"
            for f in fams
        )
        print(f"{name:<11}{cells}")
    print(f"\nn per family: " + ", ".join(f"{f}={rows[0][1][f][1]}" for f in fams))

    print("\nPer-template (LC-oracle / RAG / IE->SQL):")
    sel = {n: t for n, _, t in rows if n in ("LC-oracle", "RAG", "IE->SQL")}
    for tid in sorted(FAMILY):
        line = f"{tid:<7}" + "".join(
            f"{100*sel[n][tid][0]/sel[n][tid][1]:>12.1f}%" if sel[n][tid][1] else f"{'-':>13}"
            for n in ("LC-oracle", "RAG", "IE->SQL")
        )
        print(line)


if __name__ == "__main__":
    main()
