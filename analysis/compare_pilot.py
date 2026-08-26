# Paraphrase pilot scoring (N2Sy-W1): score original vs paraphrased runs with
# the paper's tolerant scorer and report per-operator-family paired deltas.
# Run on spc01: .venv/bin/python compare_pilot.py
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for cand in (HERE.parent / "emnlp_supplementary", HERE / "emnlp_supplementary"):
    if cand.exists():
        sys.path.insert(0, str(cand))
        break

from aggqa.eval.eval_tolerant import load_questions, load_predictions, load_config, score_one  # noqa: E402

ROOT = Path(sys.path[0])
PILOT = HERE / "pilot" if (HERE / "pilot").exists() else HERE.parent / "pilot"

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

cfg = load_config(str(ROOT / "benchmark/templates_config.json"))
qs_orig = load_questions(str(PILOT / "subset_original.jsonl"))
qs_para = load_questions(str(PILOT / "subset_para.jsonl"))


def score_run(pred_path, questions):
    preds = load_predictions(str(pred_path))
    out = {}
    for qid, q in questions.items():
        p = preds.get(qid)
        if p is None:
            continue
        out[qid] = score_one(q, p, cfg[q["id"]])["recall_no_prov"]
    return out


def table(name, s_orig, s_para, questions):
    fam_o, fam_p, fam_n = defaultdict(float), defaultdict(float), defaultdict(int)
    common = sorted(set(s_orig) & set(s_para))
    for qid in common:
        fam = FAMILY.get(questions[qid]["id"], questions[qid]["id"])
        fam_o[fam] += s_orig[qid]; fam_p[fam] += s_para[qid]; fam_n[fam] += 1
    lines = [f"### {name} (paired n={len(common)})",
             "| Family | n | orig | para | delta |", "|---|---|---|---|---|"]
    tot_o = sum(s_orig[q] for q in common); tot_p = sum(s_para[q] for q in common)
    for fam in sorted(fam_n):
        n = fam_n[fam]
        o, p = fam_o[fam] / n * 100, fam_p[fam] / n * 100
        lines.append(f"| {fam} | {n} | {o:.1f} | {p:.1f} | {p - o:+.1f} |")
    n = len(common)
    lines.append(f"| **ALL** | {n} | {tot_o/n*100:.1f} | {tot_p/n*100:.1f} | {(tot_p-tot_o)/n*100:+.1f} |")
    # biggest per-question flips for inspection
    flips = sorted(common, key=lambda q: abs(s_orig[q] - s_para[q]), reverse=True)[:5]
    lines.append("\nLargest per-question deltas:")
    for qid in flips:
        d = s_para[qid] - s_orig[qid]
        if abs(d) < 1e-9:
            break
        lines.append(f"- {questions[qid]['id']} {qid[:8]}: {s_orig[qid]:.2f} -> {s_para[qid]:.2f} ({d:+.2f})")
    return "\n".join(lines)


parts = []
for name, d_orig, d_para in [
    ("LC-oracle", "lc_orig", "lc_para"),
    ("RAG", "rag_orig", "rag_para"),
]:
    po = PILOT / d_orig / "predictions.jsonl"
    pp = PILOT / d_para / "predictions.jsonl"
    if not (po.exists() and pp.exists()):
        parts.append(f"### {name}: predictions missing, skipped")
        continue
    parts.append(table(name, score_run(po, qs_orig), score_run(pp, qs_para), qs_orig))

out = "# Paraphrase pilot — original vs paraphrased (tolerant ±7d recall)\n\n" + "\n\n".join(parts) + "\n"
(PILOT / "pilot_comparison.md").write_text(out, encoding="utf-8")
print(out)
