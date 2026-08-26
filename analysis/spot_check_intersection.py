# Spot check: are LC-oracle / RAG intersection predictions literally empty lists,
# and what does IE->SQL's "excess" on intersection look like vs gold?
import gzip, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "emnlp_supplementary"

gold = {}
with gzip.open(ROOT / "benchmark/questions/questions.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        q = json.loads(line)
        gold[q["qid"]] = q

def show(paradigm, path, templates, k=3, trunc=260):
    print(f"\n================ {paradigm} ================")
    shown = 0
    with open(ROOT / path, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o["id"] in templates and shown < k:
                g = gold[o["qid"]]
                gt_items = [r.get("firm_ticker") for r in g["gt"]]
                print(f"[{o['id']}] {g['nl_question'][:100]}")
                print(f"  gold ({g['gt_size']}): {gt_items}")
                print(f"  pred: {json.dumps(o['answer'], ensure_ascii=False)[:trunc]}")
                shown += 1

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t = ("B.3.1", "B.3.2")
    show("LC-oracle", "aggqa/baselines/lc_oracle/predictions/predictions_qwen3_27b.jsonl", t)
    show("IE->SQL", "aggqa/baselines/ie_sql/predictions/predictions_qwen3_27b.jsonl", t, trunc=400)
