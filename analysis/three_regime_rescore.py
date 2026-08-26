# RcZP-C1: re-score all paradigms under three matching regimes.
#   strict  - exact date match (tolerance 0)
#   ±7d     - the paper's primary metric (tolerance 7)
#   alias   - ±7d plus alias-normalized non-date fields: case-fold, strip
#             exchange suffixes ("CG.O" -> "CG"), strip legal-suffix tokens
#             from underscore names (palo_alto_networks_inc -> palo_alto_networks)
# Usage: python three_regime_rescore.py
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "emnlp_supplementary"
sys.path.insert(0, str(ROOT))

import aggqa.eval.eval_tolerant as ET  # noqa: E402

PARADIGMS = {
    "LC-oracle": "aggqa/baselines/lc_oracle/predictions/predictions_qwen3_27b.jsonl",
    "RAG":       "aggqa/baselines/naive_rag/predictions/predictions_qwen3_27b.jsonl",
    "ReAct":     "aggqa/baselines/react/predictions/predictions_qwen3_27b.jsonl",
    "GR-local":  "aggqa/baselines/graphrag/predictions/predictions_local.jsonl",
    "GR-global": "aggqa/baselines/graphrag/predictions/predictions_global_final.jsonl",
    "IE->SQL":   "aggqa/baselines/ie_sql/predictions/predictions_qwen3_27b.jsonl",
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

_LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "llc", "plc", "co", "company",
                   "holdings", "group", "sa", "nv", "ag"}


def _alias_norm(v):
    if not isinstance(v, str):
        return v
    s = v.strip().upper()
    if "." in s:                      # exchange-suffixed tickers: CG.O -> CG
        s = s.split(".", 1)[0]
    toks = s.lower().split("_")
    while len(toks) > 1 and toks[-1] in _LEGAL_SUFFIXES:
        toks = toks[:-1]
    return "_".join(toks).upper()


_orig_matches = ET._matches_with_tolerance


def _alias_matches(gt_row, pred_row, identity_keys, identity_keys_sorted, tol):
    if not isinstance(pred_row, dict):
        return False
    g2 = {k: (_alias_norm(gt_row.get(k)) if not ET._is_date_field(k) else gt_row.get(k))
          for k in (list(identity_keys or []) + list(identity_keys_sorted or []))}
    p2 = {k: (_alias_norm(pred_row.get(k)) if not ET._is_date_field(k) else pred_row.get(k))
          for k in (list(identity_keys or []) + list(identity_keys_sorted or []))}
    return _orig_matches(g2, p2, identity_keys, identity_keys_sorted, tol)


def run_regime(qs, cfg_all, preds, tol, alias):
    ET.TOLERANCE_DAYS = tol
    ET._matches_with_tolerance = _alias_matches if alias else _orig_matches
    tot, n = 0.0, 0
    fam_t, fam_n = defaultdict(float), defaultdict(int)
    for qid, q in qs.items():
        p = preds.get(qid)
        if p is None:
            continue
        s = ET.score_one(q, p, cfg_all[q["id"]])["recall_no_prov"]
        tot += s; n += 1
        fam = FAMILY.get(q["id"], q["id"])
        fam_t[fam] += s; fam_n[fam] += 1
    return (100 * tot / n if n else 0,
            {f: 100 * fam_t[f] / fam_n[f] for f in fam_n}, n)


def main():
    qs = ET.load_questions(str(ROOT / "benchmark/questions/questions.jsonl.gz"))
    cfg_all = ET.load_config(str(ROOT / "benchmark/templates_config.json"))
    regimes = [("strict", 0, False), ("±7d", 7, False), ("alias±7d", 7, True)]

    lines = ["| Paradigm | strict | ±7d (paper) | alias±7d |", "|---|---|---|---|"]
    fam_detail = {}
    for name, rel in PARADIGMS.items():
        preds = ET.load_predictions(str(ROOT / rel))
        row = []
        for rname, tol, alias in regimes:
            overall, fams, n = run_regime(qs, cfg_all, preds, tol, alias)
            row.append(overall)
            fam_detail[(name, rname)] = fams
        lines.append(f"| {name} | {row[0]:.1f} | {row[1]:.1f} | {row[2]:.1f} |")
    out = "\n".join(lines)
    print(out)
    print("\nPer-family (±7d -> alias±7d deltas):")
    for name in PARADIGMS:
        f7 = fam_detail[(name, "±7d")]
        fa = fam_detail[(name, "alias±7d")]
        deltas = ", ".join(f"{f}:{fa[f]-f7[f]:+.1f}" for f in sorted(f7) if abs(fa[f]-f7[f]) > 0.05)
        print(f"  {name}: {deltas or 'no change'}")
    print("\nPer-family (strict -> ±7d deltas):")
    for name in PARADIGMS:
        fs = fam_detail[(name, "strict")]
        f7 = fam_detail[(name, "±7d")]
        deltas = ", ".join(f"{f}:{f7[f]-fs[f]:+.1f}" for f in sorted(fs) if abs(f7[f]-fs[f]) > 0.05)
        print(f"  {name}: {deltas or 'no change'}")
    Path(HERE / "three_regime_2026-07-11.md").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
