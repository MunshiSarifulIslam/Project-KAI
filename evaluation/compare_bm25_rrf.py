"""Compare production BM25 routes using reproducible, offline query variants."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

from evaluation.compare_production_retrieval import calculate_metrics
from generation.answer_generator import retrieve_knowledge
from retrieval.bm25_search import QUERY_SYNONYMS, tokenize


ROOT = Path(__file__).resolve().parent.parent
CASES_FILE = ROOT / "evaluation" / "test_cases.json"


def build_query_variants(question, limit=3):
    """Create bounded terminology variants without calling a language model."""
    if limit < 0:
        raise ValueError("limit must be nonnegative")

    variants = []
    seen = set()
    tokens = tokenize(question)
    for token in tokens:
        if token in seen or token not in QUERY_SYNONYMS:
            continue
        seen.add(token)
        for synonym in QUERY_SYNONYMS[token]:
            if len(variants) >= limit:
                return variants
            variant = " ".join(synonym if word == token else word for word in tokens)
            if variant not in variants:
                variants.append(variant)
    return variants


def compare_cases(cases):
    results = []
    for case in cases:
        if not case.get("should_be_answerable", True):
            continue
        relevant = set(case.get("expected_chunk_ids", []))
        if not relevant:
            continue
        question = case["question"]
        variants = build_query_variants(question)
        rankings = {}
        for strategy in ("bm25_expanded", "bm25_rrf"):
            with redirect_stdout(io.StringIO()):
                chunks = retrieve_knowledge(
                    question, top_k=7, retrieval_strategy=strategy,
                    search_queries=variants,
                )
            rankings[strategy] = [chunk["chunk_id"] for chunk in chunks]
        results.append({
            "case_id": case["id"],
            "baseline": calculate_metrics(rankings["bm25_expanded"], relevant),
            "candidate": calculate_metrics(rankings["bm25_rrf"], relevant),
        })
    return results


def render_report(results):
    if not results:
        raise ValueError("No answerable cases with expected chunks")
    lines = [
        "# Expanded BM25 versus multi-query RRF",
        "",
        f"Cases: {len(results)}. Cutoff: 7.",
        "",
        "Both routes use the production retriever. RRF uses up to three "
        "deterministic terminology variants from the BM25 synonym map. "
        "These are a proxy for the query-analysis model's suggestions. "
        "No Gemini calls are made.",
        "",
        "| Metric | Expanded BM25 | RRF | Change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for metric in ("top1", "mrr", "ndcg", "recall"):
        baseline = sum(r["baseline"][metric] for r in results) / len(results)
        candidate = sum(r["candidate"][metric] for r in results) / len(results)
        lines.append(
            f"| {metric} | {baseline:.4f} | {candidate:.4f} | "
            f"{candidate - baseline:+.4f} |"
        )
    lines.extend([
        "",
        "## Per-case results",
        "",
        "| Case | BM25 MRR | RRF MRR | BM25 NDCG | RRF NDCG | "
        "BM25 recall | RRF recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for result in results:
        b, c = result["baseline"], result["candidate"]
        lines.append(
            f"| {result['case_id']} | {b['mrr']:.4f} | {c['mrr']:.4f} | "
            f"{b['ndcg']:.4f} | {c['ndcg']:.4f} | "
            f"{b['recall']:.4f} | {c['recall']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "evaluation" / "bm25_rrf_comparison.md",
    )
    args = parser.parse_args()
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))["test_cases"]
    report = render_report(compare_cases(cases))
    args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
