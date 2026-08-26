# Compute gold-article coverage@k from a precache retrieval cache (k<=200).
# Coverage (Table-10 sense): fraction of a question's gold-attesting articles
# whose content appears in the top-k retrieved chunks (dedup by article_url).
#
# Usage (on spc01 or laptop):
#   python coverage_at_k.py --cache retrieval_cache_k200.jsonl \
#       --questions <bundle>/benchmark/questions/questions.jsonl.gz
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for cand in (HERE.parent / "emnlp_supplementary", HERE / "emnlp_supplementary"):
    if cand.exists():
        sys.path.insert(0, str(cand))
        break

from aggqa.eval.eval_tolerant import load_questions, collect_gt_urls  # noqa: E402

KS = [10, 30, 50, 100, 200]


def _doc_url(d):
    """article_url regardless of pymilvus nesting: metadata.article_url
    (retriever's intended rename) or metadata.entity.url (pymilvus 2.5.18
    Hit proxy, observed in the 2026-07-11 rerun)."""
    md = d.get("metadata") or {}
    return md.get("article_url") or md.get("url") or (md.get("entity") or {}).get("url")

FAMILY = {  # sub_axis -> operator family (paper Table 4 grouping)
    "A.1": "filter_project", "A.2": "filter_project", "A.3": "role_type",
    "B.1": "temporal_join", "B.2": "ordering", "B.3": "intersection",
    "B.4": "count_group",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", default="coverage_at_k.md")
    args = ap.parse_args()

    qs = load_questions(args.questions)

    per_q = []  # (qid, sub_axis, {k: coverage})
    with open(args.cache, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q = qs.get(row["qid"])
            if q is None:
                continue
            gold_urls = set()
            for g in q.get("gt") or []:
                gold_urls |= collect_gt_urls(g)
            if not gold_urls:
                continue
            # ranked article list: first appearance of each article_url
            seen, ranked_articles = set(), []
            for d in row["docs"]:
                u = _doc_url(d)
                if u and u not in seen:
                    seen.add(u)
                    ranked_articles.append(u)
            cov = {}
            for k in KS:
                # top-k CHUNKS ~ paper's budget unit; approximate with chunk
                # positions: count articles appearing within first k chunks.
                arts_in_k = set()
                for d in row["docs"][:k]:
                    u = _doc_url(d)
                    if u:
                        arts_in_k.add(u)
                cov[k] = len(gold_urls & arts_in_k) / len(gold_urls)
            per_q.append((row["qid"], q.get("sub_axis", "?"), cov))

    def agg(rows):
        return {k: sum(c[k] for _, _, c in rows) / len(rows) for k in KS} if rows else {}

    by_family = defaultdict(list)
    for r in per_q:
        by_family[FAMILY.get(r[1], r[1])].append(r)

    lines = [f"# Gold-article coverage@k (n={len(per_q)} questions with provenance)\n",
             "| Group | n | " + " | ".join(f"k={k}" for k in KS) + " |",
             "|---|---|" + "---|" * len(KS)]
    overall = agg(per_q)
    lines.append("| ALL | " + str(len(per_q)) + " | "
                 + " | ".join(f"{overall[k]:.3f}" for k in KS) + " |")
    for fam in sorted(by_family):
        a = agg(by_family[fam])
        lines.append(f"| {fam} | {len(by_family[fam])} | "
                     + " | ".join(f"{a[k]:.3f}" for k in KS) + " |")
    out = "\n".join(lines) + "\n"
    Path(args.out).write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
