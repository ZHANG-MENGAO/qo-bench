# QO-Bench

[![arXiv](https://img.shields.io/badge/arXiv-2606.04646-b31b1b.svg)](https://arxiv.org/abs/2606.04646)
[![EMNLP 2026](https://img.shields.io/badge/EMNLP%202026-Findings-blue.svg)](https://arxiv.org/abs/2606.04646)
[![Dataset on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-qo--bench-yellow.svg)](https://huggingface.co/datasets/Mariooo/qo-bench)
[![Code License: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Data License: CC BY-NC 4.0](https://img.shields.io/badge/data-CC--BY--NC--4.0-lightgrey.svg)](DATA_LICENSE)

**QO-Bench: Diagnosing Query-Operator-Preserving Retrieval over Typed Event Tuples**
Accepted to *Findings of the Association for Computational Linguistics: EMNLP 2026*.
Preprint: [arXiv:2606.04646](https://arxiv.org/abs/2606.04646)

**Authors**: Mengao Zhang, Xiang Yang\*, Chang Liu, Tianhui Tan, Ke-Wei Huang
Asian Institute of Digital Finance, National University of Singapore.
Correspondence: Mengao Zhang (`mengaoz@nus.edu.sg`).
\*Work done during an internship at the Asian Institute of Digital Finance, National University of Singapore.

This repository contains the **QO-Bench** benchmark, the 5 deployable
baseline paradigms, the long-context oracle ceiling, the IE pipeline that
derives the benchmark's ground truth, the per-paradigm predictions reported
in the paper, and the analysis scripts behind the paper's appendices.

## What's in this repository

```
qo-bench/
├── README.md                          (this file)
├── LICENSE                            (MIT — code)
├── DATA_LICENSE                       (CC-BY-NC-4.0 — benchmark questions + derived data)
├── RESPONSIBLE_NLP_CHECKLIST.md       (ARR responsible-NLP checklist, as submitted)
├── requirements.txt                   (pinned Python deps)
│
├── qobench/                           (the QO-Bench Python package)
│   ├── baselines/                     (5 deployable paradigms + LC-oracle ceiling + no-context floor)
│   │   ├── naive_rag.py               (RAG: hybrid dense+BM25 retrieval, top-30 reranked, Qwen3.6-27B answers)
│   │   ├── react.py + react_agent.py + notebook.py  (ReAct RAG: agentic, ≤5 retrieval calls per question)
│   │   ├── lc_oracle.py               (LC-oracle: ceiling, fed gold-attested chunks per question)
│   │   ├── no_context.py              (no-context: floor, closed-book control)
│   │   ├── graphrag/                  (GraphRAG: local + global search; graphrag==3.0.9, stock source)
│   │   └── ie_sql/                    (IE→SQL: schema-gen + Qwen3.6-27B extraction + per-template SQL)
│   ├── infra/                         (Milvus hybrid retriever + Qwen3 embed + reranker + date filter)
│   ├── eval/                          (the scorer used in the paper — strict + tolerant ±7d)
│   ├── prompts/                       (shared system+user prompt scaffold)
│   └── scripts/                       (reproducibility helpers — precache retrieval, verify embedding parity)
│
├── benchmark/                         (QO-Bench)
│   ├── event_definitions.md           (8 corporate-event types, anchored to SEC 8-K items)
│   ├── templates_config.json          (18-template scoring config; paper A/B IDs)
│   └── questions/questions.jsonl.gz   (785 questions: rendered NL text + typed gold)
│
├── extraction/                        (attestation pipeline that built the benchmark's GT)
│   └── attestation_pipeline.py        (3-judge attestation runner; secrets scrubbed)
│
├── analysis/                          (scripts behind the paper's appendix analyses; see below)
│
└── docs/
    ├── BENCHMARK.md                   (how the 18 templates + 614 events × 22,984 articles are constructed)
    ├── BASELINES.md                   (per-baseline implementation details — all 5 paradigms + LC-oracle)
    ├── INFRA.md                       (Milvus / vLLM / OpenRouter / GraphRAG environment expectations)
    └── IE_PIPELINE.md                 (the schema-first IE → 3-judge attestation pipeline that produced the GT)
```

## QO-Bench at a glance

- **Corpus**: 22,984 NASDAQ FNSPID news articles (2010–2023)
- **Events**: 614 single-article-attestable corporate events across 8 types
  (M&A {announce, complete, cancel, rumor}, CEO change, CFO change, IPO, stock split)
- **Templates**: 18 query templates (4 Capability A + 14 Capability B)
- **Questions**: 785 (200 Cap A + 585 Cap B), released in `benchmark/questions/questions.jsonl.gz`
  and mirrored on [Hugging Face](https://huggingface.co/datasets/Mariooo/qo-bench)
- **Ground truth**: deterministic — computed from typed event tuples, no
  LLM-as-judge at scoring time

## What's NOT included, and why

- **No Milvus host, vLLM endpoint, or OpenRouter API key** — these are
  external services. `docs/INFRA.md` documents what's expected; users
  need their own infrastructure to fully re-run the retrieval baselines.
- **No raw S&P Capital IQ KeyDev event rows** — proprietary, license forbids
  redistribution. The benchmark ships only public-identifier event tuples
  (ticker, anchor date, role, counterparty) keyed to FNSPID provenance.
  `docs/IE_PIPELINE.md` documents the upstream.
- **No FNSPID news corpus** (~28 GB) — public dataset, easy to fetch
  independently (see "How to reproduce" below).

The per-paradigm predictions and tolerant-scored `eval_results` reported in
the paper **are** included under `qobench/baselines/<paradigm>/` for inspection
and re-scoring.

## How to navigate

1. Start with `benchmark/README.md` — what QO-Bench is.
2. Then `docs/BENCHMARK.md` — how the 18 primary templates × 614 events
   produce the questions.
3. Then `docs/BASELINES.md` — what each of the 5 paradigms does + the
   LC-oracle ceiling.
4. To inspect any specific baseline: `qobench/baselines/<name>/` or
   `qobench/baselines/<name>.py`.
5. For the IE pipeline that built the benchmark itself, not the baseline:
   `docs/IE_PIPELINE.md` + `extraction/`.

## How to reproduce

Everything needed to reproduce the paper's numbers is in this repository plus
widely-used public infrastructure (Milvus, vLLM / Hugging Face models, the
public FNSPID corpus). No S&P/Capital IQ access is needed: the gold answers
are released in `benchmark/questions/questions.jsonl.gz` (the `gt` field).

```
# 0. Install (Python 3.10+)
python -m pip install -r requirements.txt

# 1. Corpus. Download the public FNSPID news dataset and keep the 22,984-article
#    subset selected by qobench/infra/v2_url_hash_whitelist.json (URL-hash list).
#    The benchmark questions already carry their rendered natural-language text
#    (the `nl_question` field), produced by qobench/infra/question_renderer.py from
#    (template id, params); rerun that module only if you regenerate questions.

# 2. Answer LLM. Serve Qwen3.6-27B with vLLM and set VLLM_ENDPOINT
#    (e.g. http://localhost:8000/v1), or set OPENROUTER_API_KEY to use a hosted
#    model. The robustness table additionally scores DeepSeek v4-flash / v4-pro
#    via OpenRouter (optional).

# 3. Retrieval index (RAG / ReAct only). Embed the corpus with Qwen3-Embedding-4B
#    (local via sentence-transformers, or DeepInfra) and load into Milvus; set
#    MILVUS_URI / MILVUS_TOKEN. qobench/scripts/precache_retrieval.py caches the
#    per-question top-k. (LC-oracle, no-context, IE->SQL need no Milvus.)

# 4. Run a paradigm -> predictions.jsonl  (each runner takes --benchmark)
python -m qobench.baselines.lc_oracle  --benchmark benchmark/questions/questions.jsonl.gz ...
python -m qobench.baselines.naive_rag  --benchmark benchmark/questions/questions.jsonl.gz ...
#   (also: react_agent, no_context, baselines/graphrag/, baselines/ie_sql/run_ie_sql.py)

# 5. Score against the released gold (tolerant +/-7d, the paper's main metric)
python -m qobench.eval.eval_tolerant \
    --questions   benchmark/questions/questions.jsonl.gz \
    --predictions predictions.jsonl \
    --config      benchmark/templates_config.json \
    --output      results.json
```

GraphRAG's already-run predictions and scores are in
`qobench/baselines/graphrag/{predictions,eval_results}/` as a reference.
LLM decoding is not perfectly deterministic, so reproduced numbers should
match the paper within small run-to-run noise rather than to the digit.

## Reproducing the appendix analyses

`analysis/` contains the scripts behind the paper's appendix tables, run
against the per-paradigm `predictions/` and `eval_results/` shipped in this
repository:

| Script | Paper table / appendix |
|---|---|
| `coverage_at_k.py` | gold-article coverage@k sweep (App. G) |
| `three_regime_rescore.py` | strict / ±7d / alias matching regimes (App. H.1) |
| `compute_set_sizes.py` | answer-set-size screen (App. H.2) |
| `macro_precision.py`, `perfect_match.py` | pool precision / F1 (App. H.3) |
| `make_paraphrase_subset.py`, `compare_pilot.py` | question-paraphrase pilot (App. H.4) |
| `graphrag_survival.py` | GraphRAG stage-wise field survival (App. I) |
| `bucket_failures.py`, `mine_failure_examples.py` | failure buckets + worked examples (App. J) |
| `internal_db_stats.py` | IE→SQL database statistics (App. F) |
| `spot_check_intersection.py`, `find_example_question.py` | spot-check utilities |

The scripts document each computation end-to-end; input paths reflect the
authors' environment and may need adjusting to your checkout.

## License

- Code: **MIT** (see `LICENSE`).
- Benchmark questions + IE outputs: **CC-BY-NC-4.0** (see `DATA_LICENSE`).
- Upstream sources (FNSPID, S&P Capital IQ KeyDev): see their original
  licenses; this repository re-uses derivative outputs only.

## Citation

If you use QO-Bench, please cite:

```bibtex
@inproceedings{zhang2026qobench,
  title     = {{QO-Bench}: Diagnosing Query-Operator-Preserving Retrieval over Typed Event Tuples},
  author    = {Zhang, Mengao and Yang, Xiang and Liu, Chang and Tan, Tianhui and Huang, Ke-Wei},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026},
  publisher = {Association for Computational Linguistics},
}
```

A preprint is available as [arXiv:2606.04646](https://arxiv.org/abs/2606.04646).
