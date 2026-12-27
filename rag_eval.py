#!/usr/bin/env python3
"""Zero-dependency RAG retrieval and grounding evaluator for JSONL datasets."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CITATION_RE = re.compile(r"\[([a-zA-Z0-9_.:-]+)\]")


def evaluate_row(row: dict[str, object], k: int) -> dict[str, float]:
    relevant = set(row.get("relevant_ids") or [])
    retrieved = list(row.get("retrieved_ids") or [])[:k]
    retrieved_set = set(retrieved)

    hits = len(relevant & retrieved_set)
    recall = hits / len(relevant) if relevant else 1.0
    precision = hits / len(retrieved) if retrieved else 0.0

    rr = 0.0
    for idx, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            rr = 1.0 / idx
            break

    answer = str(row.get("answer", ""))
    answer_lower = answer.lower()
    keywords = [str(w).lower() for w in (row.get("expected_keywords") or [])]
    kw_cov = sum(1 for kw in keywords if kw in answer_lower) / len(keywords) if keywords else 1.0

    citations = CITATION_RE.findall(answer)
    citation_ok = (
        sum(1 for c in citations if c in retrieved_set) / len(citations) if citations else 1.0
    )

    return {
        "recall": recall,
        "precision": precision,
        "mrr": rr,
        "keyword_coverage": kw_cov,
        "citation_grounding": citation_ok,
    }


def evaluate_file(path: Path, k: int) -> tuple[dict[str, float], int]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No evaluation rows found in {path}")
    metrics = [evaluate_row(r, k) for r in rows]
    keys = metrics[0].keys()
    summary = {key: sum(m[key] for m in metrics) / len(metrics) for key in keys}
    return summary, len(rows)


def to_markdown(summary: dict[str, float], count: int, k: int) -> str:
    return "\n".join(
        [
            f"# RAG Evaluation Scorecard (n={count}, k={k})",
            "",
            "| Metric | Score |",
            "| --- | --- |",
            f"| Recall@{k} | {summary['recall']:.1%} |",
            f"| Precision@{k} | {summary['precision']:.1%} |",
            "| MRR | " + f"{summary['mrr']:.3f} |",
            f"| Keyword Coverage | {summary['keyword_coverage']:.1%} |",
            f"| Citation Grounding | {summary['citation_grounding']:.1%} |",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG outputs from a JSONL file.")
    parser.add_argument("dataset", help="Path to JSONL evaluation dataset.")
    parser.add_argument("--k", type=int, default=3, help="Top-K cutoff for retrieval metrics.")
    parser.add_argument("--markdown", default=None, help="Optional path to save Markdown report.")
    args = parser.parse_args()

    summary, count = evaluate_file(Path(args.dataset), max(1, args.k))
    md = to_markdown(summary, count, max(1, args.k))
    if args.markdown:
        Path(args.markdown).write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
