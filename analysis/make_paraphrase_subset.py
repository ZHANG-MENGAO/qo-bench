# Paraphrase pilot (N2Sy-W1): sample N questions per template, paraphrase the
# nl_question via OpenRouter, emit paired benchmark files + a review table.
#
# Outputs (in workfiles/paraphrase_pilot/):
#   subset_original.jsonl  - sampled records, verbatim
#   subset_para.jsonl      - same records, nl_question replaced by paraphrase
#   review_table.md        - side-by-side for the manual pass
#
# Usage: python make_paraphrase_subset.py [--per-template 5] [--model openai/gpt-5.5]
import argparse
import gzip
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "emnlp_supplementary"
OUT = HERE / "paraphrase_pilot"
OUT.mkdir(exist_ok=True)

PROMPT = """Rewrite the question below so that its wording and sentence structure differ substantially from the original, while its meaning stays EXACTLY identical.

Hard constraints:
- Copy every date, year, event type name (e.g. M&A_announce, CEO_change, IPO), role word (buyer/seller/target), firm name or ticker VERBATIM — do not reword, expand, or abbreviate them.
- Do not add, drop, or weaken any condition (time windows, "distinct", "BOTH ... AND", ordering, counts).
- Keep it a single question of similar length. No preamble, no explanation.
- The rewrite must not be a trivial synonym swap: change the syntactic frame (e.g. cleft, passive, fronted adverbial, imperative "Identify ...").

Question: {q}

Rewritten question:"""


def load_key():
    for envfile in (HERE.parent / ".env", ROOT / ".env"):
        if envfile.exists():
            for line in envfile.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip()
    raise SystemExit("OPENROUTER_API_KEY not found in .env")


def paraphrase(key: str, model: str, question: str) -> str:
    for attempt in range(4):
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model,
                    "temperature": 0.7,
                    "messages": [{"role": "user", "content": PROMPT.format(q=question)}],
                },
                timeout=120,
            )
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
            # strip accidental quotes/markdown
            return text.strip('"').strip()
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-template", type=int, default=5)
    ap.add_argument("--model", default="openai/gpt-5.5")
    ap.add_argument("--seed", type=int, default=14843)
    args = ap.parse_args()

    key = load_key()
    by_tmpl = defaultdict(list)
    with gzip.open(ROOT / "benchmark/questions/questions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            by_tmpl[q["id"]].append(q)

    rng = random.Random(args.seed)
    sampled = []
    for tmpl in sorted(by_tmpl):
        pool = by_tmpl[tmpl]
        sampled.extend(rng.sample(pool, min(args.per_template, len(pool))))
    print(f"sampled {len(sampled)} questions across {len(by_tmpl)} templates")

    orig_f = open(OUT / "subset_original.jsonl", "w", encoding="utf-8")
    para_f = open(OUT / "subset_para.jsonl", "w", encoding="utf-8")
    rows = ["| # | tmpl | original | paraphrase |", "|---|---|---|---|"]
    for i, q in enumerate(sampled, 1):
        orig = q["nl_question"]
        para = paraphrase(key, args.model, orig)
        orig_f.write(json.dumps(q, ensure_ascii=False) + "\n")
        q2 = dict(q)
        q2["nl_question"] = para
        q2["paraphrase_of"] = orig
        para_f.write(json.dumps(q2, ensure_ascii=False) + "\n")
        rows.append(f"| {i} | {q['id']} | {orig} | {para} |")
        print(f"[{i}/{len(sampled)}] {q['id']}")
    orig_f.close(); para_f.close()
    (OUT / "review_table.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
