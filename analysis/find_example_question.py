# Pull concrete question instances for the rebuttal's running example:
# a small-gold B.3.2 (cross-window same-role intersection) and the B.3.1 (2013)
# LC-oracle empty-set failure already spot-checked.
import gzip, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "emnlp_supplementary"

def main():
    picks = []
    with gzip.open(ROOT / "benchmark/questions/questions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["id"] == "B.3.2" and 1 <= q["gt_size"] <= 3:
                picks.append(q)
    print(f"B.3.2 with gt_size 1-3: {len(picks)} candidates\n")
    for q in picks[:4]:
        print(f"qid={q['qid']}")
        print(f"  params: {json.dumps(q['params'])}")
        print(f"  question: {q['nl_question']}")
        gold = [(r.get("firm_ticker"), r.get("anchor_date"), r.get("role")) for r in q["gt"]]
        print(f"  gold ({q['gt_size']}): {gold}\n")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
