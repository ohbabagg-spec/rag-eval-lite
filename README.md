# RAG Eval Lite

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#quickstart)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-blue)](#quickstart)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A **zero-dependency Python RAG evaluation toolkit** for benchmarking retrieval and answer quality locally against a JSONL golden dataset — before you deploy prompt, chunking, or embedding changes.

---

## Metrics Computed

| Metric | What It Measures |
| --- | --- |
| **Recall@K** | Fraction of expected source doc IDs retrieved in the top K results |
| **Precision@K** | Fraction of retrieved top K docs that are actually relevant |
| **MRR** | Mean Reciprocal Rank — rewards placing the right source #1 |
| **Keyword Coverage** | Share of expected factual terms present in the generated answer |
| **Citation Match** | Whether every cited `[doc_id]` was actually in the retrieved context |

## Quickstart

```bash
python rag_eval.py sample_eval.jsonl --k 3 --markdown scorecard.md
```

## Input Format (`JSONL`)

Each line represents one evaluated RAG question:

```json
{"id": "q1", "query": "How do I reset API keys?", "relevant_ids": ["doc-auth"], "retrieved_ids": ["doc-auth", "doc-billing"], "answer": "Rotate keys inside Settings -> Security [doc-auth].", "expected_keywords": ["rotate", "settings"]}
```

## License

Released under the [MIT License](LICENSE).
