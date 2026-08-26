# Mine concrete "gold article reached the context, yet the answer is wrong" examples
# for UYxS Q3+Q7 / N2Sy Q3. Runs fully offline against the supplementary bundle.
# Usage: python mine_failure_examples.py  (from workfiles/)
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "emnlp_supplementary"
sys.path.insert(0, str(ROOT))

from aggqa.eval.eval_tolerant import (  # noqa: E402
    load_questions, load_predictions, load_config,
    score_one, collect_gt_urls, _matches_with_tolerance,
)

qs_by_qid = load_questions(str(ROOT / "benchmark/questions/questions.jsonl.gz"))
cfg_all = load_config(str(ROOT / "benchmark/templates_config.json"))


def pred_urls(pred_row):
    if not isinstance(pred_row, dict):
        return set()
    return {u for u in (pred_row.get("cited_urls") or []) if u}


def analyze(name, pred_path, max_show=6):
    preds = load_predictions(str(ROOT / pred_path))
    print(f"\n{'='*90}\n{name}: {len(preds)} predictions\n{'='*90}")

    # --- 1. Intersection templates (B.3.*): empty-set rate ---
    inter = [p for qid, p in preds.items()
             if qs_by_qid.get(qid, {}).get("id", "").startswith("B.3")]
    if inter:
        empty = [p for p in inter if not p.get("answer")]
        zero = sum(
            1 for p in inter
            if score_one(qs_by_qid[p["qid"]], p,
                         cfg_all[qs_by_qid[p["qid"]]["id"]])["recall_no_prov"] == 0
        )
        print(f"[B.3 intersection] n={len(inter)}  empty-answer={len(empty)} "
              f"({100*len(empty)/len(inter):.1f}%)  zero-recall={zero} "
              f"({100*zero/len(inter):.1f}%)")
        for p in inter:
            rec = qs_by_qid[p["qid"]]
            golds = sorted({str(g.get("firm_ticker")) for g in rec.get("gt", [])})
            if rec["id"] == "B.3.1" and set(golds) & {"BGC", "NDAQ"}:
                print(f"  B.3.1 qid={p['qid'][:8]} params={rec.get('params')} "
                      f"gold={golds} pred={p.get('answer')}")

    # --- 2. Cited-gold-URL-yet-wrong rows (list_recall templates) ---
    print("\n[rows that CITE a gold article yet fail to match its gold event]")
    shown = 0
    for qid, p in preds.items():
        rec = qs_by_qid.get(qid)
        if rec is None or not isinstance(p.get("answer"), list):
            continue
        c = cfg_all[rec["id"]]
        if c.get("scoring") != "list_recall" or c.get("preserves_order"):
            continue
        idk = c.get("identity_keys") or []
        recall = score_one(rec, p, c)["recall_no_prov"]
        if recall >= 1:
            continue
        for g in rec.get("gt", []):
            gu = collect_gt_urls(g)
            if not gu:
                continue
            idks = c.get("identity_keys_sorted") or []
            matched = any(_matches_with_tolerance(g, pr, idk, idks, 7)
                          for pr in p["answer"] if isinstance(pr, dict))
            if matched:
                continue
            citing = [pr for pr in p["answer"] if pred_urls(pr) & gu]
            if not citing:
                continue
            pr = citing[0]
            diffs = {k: (g.get(k), pr.get(k)) for k in idk
                     if str(g.get(k)) != str(pr.get(k))}
            print(f"\n  qid={qid[:8]} tmpl={rec['id']} recall={recall:.2f}")
            print(f"  Q: {rec['nl_question'][:150]}")
            print(f"  gold row: { {k: g.get(k) for k in idk} }")
            print(f"  pred row: { {k: pr.get(k) for k in idk} }  <- cites the gold article")
            print(f"  diffs   : {diffs}")
            print(f"  gold url: {sorted(gu & pred_urls(pr))[0][:120]}")
            shown += 1
            break
        if shown >= max_show:
            break
    print(f"\n  (shown {shown} examples)")


analyze("LC-ORACLE (qwen3_27b)", "aggqa/baselines/lc_oracle/predictions/predictions_qwen3_27b.jsonl")
analyze("NAIVE-RAG (qwen3_27b)", "aggqa/baselines/naive_rag/predictions/predictions_qwen3_27b.jsonl")
analyze("REACT (qwen3_27b)", "aggqa/baselines/react/predictions/predictions_qwen3_27b.jsonl")
