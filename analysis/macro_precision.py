# Macro-averaged pool-precision / recall / F1 per paradigm, responding to
# N2Sy-W2 ("report precision") with the honest pooled-gold caveat.
#
# Per list-valued question q (same identity keys, +/-7d tolerance as the paper):
#   precision(q) = |pred rows matching >=1 gold row| / |pred rows|   (pred nonempty)
#   recall(q)    = |gold rows matched by >=1 pred row| / |gold rows|
#   f1(q)        = harmonic mean (defined when pred nonempty)
# Macro averages: precision/F1 over questions with nonempty predictions
# (n_prec); recall over all questions (n). Under a pooled (incomplete) gold,
# precision is a LOWER BOUND: unjudged real events count as errors.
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


def prf(record, prediction, cfg):
    ik = cfg.get("identity_keys") or []
    iks = cfg.get("identity_keys_sorted") or []
    gt_rows = record.get("gt") or []
    pred_items = prediction.get("answer") or []
    if not isinstance(pred_items, list):
        pred_items = []
    if not gt_rows:
        return None  # no gold rows; out of scope
    r_hit = sum(
        1 for g in gt_rows
        if any(_matches_with_tolerance(g, p, ik, iks, TOLERANCE_DAYS) for p in pred_items)
    )
    rec = r_hit / len(gt_rows)
    if not pred_items:
        return {"p": None, "r": rec, "f": None}
    p_hit = sum(
        1 for p in pred_items
        if any(_matches_with_tolerance(g, p, ik, iks, TOLERANCE_DAYS) for g in gt_rows)
    )
    prec = p_hit / len(pred_items)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"p": prec, "r": rec, "f": f1}


def main():
    qs = load_questions(str(ROOT / "benchmark/questions/questions.jsonl.gz"))
    cfg_all = load_config(str(ROOT / "benchmark/templates_config.json"))
    fams = ["filter_project", "role_type", "temporal_join", "ordering",
            "intersection", "count_group", "ALL"]
    print("Macro pool-precision / recall / F1 (%), list-valued templates,")
    print("tolerant identity rules; precision & F1 over nonempty predictions only\n")
    hdr = f"{'paradigm':<11}{'macro-P':>9}{'macro-R':>9}{'macro-F1':>9}{'n_prec':>7}   per-family macro-P: " + " ".join(f[:6] for f in fams[:-1])
    print(hdr)
    for name, rel in PARADIGMS.items():
        preds = load_predictions(str(ROOT / rel))
        P = defaultdict(list); R = []; F = []
        for qid, q in qs.items():
            tid = q.get("id")
            if tid not in FAMILY:
                continue
            cfg = cfg_all[tid]
            if cfg.get("scoring") != "list_recall":
                continue
            s = prf(q, preds.get(qid) or {"answer": []}, cfg)
            if s is None:
                continue
            R.append(s["r"])
            if s["p"] is not None:
                P[FAMILY[tid]].append(s["p"]); P["ALL"].append(s["p"]); F.append(s["f"])
        mp = 100 * sum(P["ALL"]) / len(P["ALL"]) if P["ALL"] else float("nan")
        mr = 100 * sum(R) / len(R)
        mf = 100 * sum(F) / len(F) if F else float("nan")
        fam_p = " ".join(
            f"{100*sum(P[f])/len(P[f]):>6.1f}" if P[f] else f"{'-':>6}"
            for f in fams[:-1]
        )
        print(f"{name:<11}{mp:>8.1f}%{mr:>8.1f}%{mf:>8.1f}%{len(P['ALL']):>7}   {fam_p}")


if __name__ == "__main__":
    main()
