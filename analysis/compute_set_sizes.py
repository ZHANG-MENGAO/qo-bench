# Overgeneration screen: |predicted set| vs |gold set| per paradigm x operator family.
# Rebuttal support for N2Sy-W2 / RcZP-C2 ("recall-only can be gamed by overgeneration").
# Raw record counts (pre-dedup/canonicalization) -> if anything OVERSTATES prediction
# size, so this is a conservative screen against the "return everything" strategy.
import gzip, json, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "emnlp_supplementary"

FAMILY = {}
for t in ["A.1.1", "A.1.2", "A.2.1"]:            FAMILY[t] = "filter_project"
for t in ["A.3.1"]:                              FAMILY[t] = "role_type"
for t in ["B.1.1", "B.1.2", "B.1.3", "B.1.4"]:   FAMILY[t] = "temporal_join"
for t in ["B.2.1", "B.2.2"]:                     FAMILY[t] = "ordering"
for t in ["B.3.1", "B.3.2", "B.3.3"]:            FAMILY[t] = "intersection"
for t in ["B.4.1", "B.4.2", "B.4.3", "B.4.4"]:   FAMILY[t] = "count_group"
SCALAR_TEMPLATES = {"B.1.5"}  # Int output; set size undefined -> excluded

PARADIGMS = {
    "LC-oracle": "aggqa/baselines/lc_oracle/predictions/predictions_qwen3_27b.jsonl",
    "RAG":       "aggqa/baselines/naive_rag/predictions/predictions_qwen3_27b.jsonl",
    "ReAct RAG": "aggqa/baselines/react/predictions/predictions_qwen3_27b.jsonl",
    "GR-local":  "aggqa/baselines/graphrag/predictions/predictions_local.jsonl",
    "GR-global": "aggqa/baselines/graphrag/predictions/predictions_global_final.jsonl",
    "IE->SQL":   "aggqa/baselines/ie_sql/predictions/predictions_qwen3_27b.jsonl",
    "No-context":"aggqa/baselines/no_context/predictions/predictions_qwen3_27b.jsonl",
}

def load_gold():
    gold = {}
    with gzip.open(ROOT / "benchmark/questions/questions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            gold[q["qid"]] = (q["id"], q["gt_size"])
    return gold

def main():
    gold = load_gold()
    fam_order = ["filter_project", "role_type", "temporal_join", "ordering",
                 "intersection", "count_group", "ALL"]
    rows = []
    for pname, rel in PARADIGMS.items():
        per_fam = {fam: [] for fam in fam_order}
        with open(ROOT / rel, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                tid, gt_size = gold[o["qid"]]
                if tid in SCALAR_TEMPLATES:
                    continue
                a = o["answer"]
                pred_size = len(a) if isinstance(a, list) else 0  # int/None -> not a set answer
                rec = (pred_size, gt_size)
                per_fam[FAMILY[tid]].append(rec)
                per_fam["ALL"].append(rec)
        for fam in fam_order:
            recs = per_fam[fam]
            if not recs:
                continue
            preds = [p for p, _ in recs]
            gts = [g for _, g in recs]
            ratios = [p / g for p, g in recs if g > 0]
            over2x = sum(1 for p, g in recs if g > 0 and p > 2 * g) / len(recs)
            empty = sum(1 for p in preds if p == 0) / len(preds)
            rows.append({
                "paradigm": pname, "family": fam, "n": len(recs),
                "mean_pred": statistics.mean(preds), "mean_gold": statistics.mean(gts),
                "median_ratio": statistics.median(ratios) if ratios else float("nan"),
                "pct_over2x": 100 * over2x, "pct_empty": 100 * empty,
            })

    out = ["# Overgeneration screen: |prediction| vs |gold| (B.1.5 scalar excluded, 735 qs)",
           "",
           "| Paradigm | Family | n | mean pred | mean gold | median pred/gold | % pred>2x gold | % empty pred |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| {paradigm} | {family} | {n} | {mean_pred:.1f} | {mean_gold:.1f} | "
                   "{median_ratio:.2f} | {pct_over2x:.1f} | {pct_empty:.1f} |".format(**r))
    text = "\n".join(out)
    (Path(__file__).parent / "overgeneration_stats.md").write_text(text, encoding="utf-8")
    print(text)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
