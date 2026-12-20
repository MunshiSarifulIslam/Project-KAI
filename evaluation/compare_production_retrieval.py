
import ast
import math
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

LOG_FILE = PROJECT_ROOT / "evaluation" / "retrieval_expanded_comparison.log"
REPORT_FILE = PROJECT_ROOT / "evaluation" / "production_retrieval_comparison.md"

BASELINE = "ASPECT_AWARE"
CANDIDATE = "BM25_EXPANDED"
CUTOFF = 7


def parse_log(path):
    """Parse expected chunks and strategy rankings from the existing log."""

    if not path.exists():
        raise FileNotFoundError(f"Evaluation log not found: {path}")

    content = path.read_text(encoding="utf-8")

    cases = {}
    blocks = re.split(r"(?=TEST CASE: )", content)

    for block in blocks:
        case_match = re.search(r"TEST CASE:\s*(RAG-\d+)", block)
        if not case_match:
            continue

        case_id = case_match.group(1)

        expected_match = re.search(
            r"Expected relevant chunks:\s*(\[.*?\])",
            block
        )

        if not expected_match:
            continue

        expected_chunks = set(ast.literal_eval(expected_match.group(1)))
        rankings = {}

        strategy_matches = list(
            re.finditer(r"Strategy:\s*([A-Z0-9_]+)", block)
        )

        for index, match in enumerate(strategy_matches):
            strategy = match.group(1)

            start = match.end()
            end = (
                strategy_matches[index + 1].start()
                if index + 1 < len(strategy_matches)
                else len(block)
            )

            strategy_block = block[start:end]

            ranked_chunks = re.findall(
                r"Rank\s+\d+:\s*(\S+)",
                strategy_block
            )

            rankings[strategy] = ranked_chunks

        cases[case_id] = {
            "expected": expected_chunks,
            "rankings": rankings
        }

    return cases


def reciprocal_rank(ranking, relevant):
    """Return reciprocal rank of the first relevant result."""

    for rank, chunk_id in enumerate(ranking, start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(ranking, relevant, k=CUTOFF):
    """Calculate binary-relevance NDCG@K."""

    ranked = ranking[:k]

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(ranked, start=1)
        if chunk_id in relevant
    )

    ideal_relevant_count = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def calculate_metrics(ranking, relevant):
    """Calculate ranking metrics for one test case."""

    top_k = ranking[:CUTOFF]

    relevant_retrieved = sum(
        1 for chunk_id in top_k if chunk_id in relevant
    )

    recall = (
        relevant_retrieved / len(relevant)
        if relevant else 0.0
    )

    return {
        "top1": int(bool(ranking) and ranking[0] in relevant),
        "mrr": reciprocal_rank(ranking, relevant),
        "ndcg": ndcg_at_k(ranking, relevant),
        "recall": recall
    }


def compare_cases(cases):
    """Compare baseline and candidate rankings."""

    results = []

    for case_id, case in sorted(cases.items()):
        rankings = case["rankings"]

        if BASELINE not in rankings or CANDIDATE not in rankings:
            print(f"WARNING: Missing strategy ranking for {case_id}")
            continue

        baseline_ranking = rankings[BASELINE]
        candidate_ranking = rankings[CANDIDATE]

        if not baseline_ranking or not candidate_ranking:
            print(f"WARNING: Empty ranking for {case_id}")
            continue

        relevant = case["expected"]

        baseline = calculate_metrics(baseline_ranking, relevant)
        candidate = calculate_metrics(candidate_ranking, relevant)

        results.append({
            "case_id": case_id,
            "baseline": baseline,
            "candidate": candidate,
            "baseline_ranking": baseline_ranking,
            "candidate_ranking": candidate_ranking,
            "ranking_changed": baseline_ranking != candidate_ranking
        })

    return results


def aggregate(results, strategy):
    """Calculate average metrics across test cases."""

    if not results:
        return {}

    metrics = ["top1", "mrr", "ndcg", "recall"]

    return {
        metric: sum(
            result[strategy][metric] for result in results
        ) / len(results)
        for metric in metrics
    }


def compare_metric_changes(results, metric):
    improved = 0
    regressed = 0
    unchanged = 0

    for result in results:
        baseline = result["baseline"][metric]
        candidate = result["candidate"][metric]

        if candidate > baseline:
            improved += 1
        elif candidate < baseline:
            regressed += 1
        else:
            unchanged += 1

    return improved, regressed, unchanged


def generate_report(results):
    baseline_avg = aggregate(results, "baseline")
    candidate_avg = aggregate(results, "candidate")

    lines = [
        "# Production Retrieval Ranking Comparison",
        "",
        f"- Baseline: `{BASELINE}`",
        f"- Candidate: `{CANDIDATE}`",
        f"- Evaluated cases: {len(results)}",
        f"- Evaluation cutoff: @{CUTOFF}",
        "- Evaluation mode: Offline; no embedding or LLM API calls",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | ASPECT_AWARE | BM25_EXPANDED | Difference |",
        "|---|---:|---:|---:|"
    ]

    for metric, label in [
        ("top1", "Top-1 Accuracy"),
        ("mrr", "MRR"),
        ("ndcg", f"NDCG@{CUTOFF}"),
        ("recall", f"Recall@{CUTOFF}")
    ]:
        baseline_value = baseline_avg[metric]
        candidate_value = candidate_avg[metric]
        difference = candidate_value - baseline_value

        lines.append(
            f"| {label} | {baseline_value:.4f} | "
            f"{candidate_value:.4f} | {difference:+.4f} |"
        )

    lines.extend([
        "",
        "## Per-Metric Improvements",
        "",
        "| Metric | Improved | Regressed | Unchanged |",
        "|---|---:|---:|---:|"
    ])

    for metric, label in [
        ("top1", "Top-1 Accuracy"),
        ("mrr", "MRR"),
        ("ndcg", f"NDCG@{CUTOFF}"),
        ("recall", f"Recall@{CUTOFF}")
    ]:
        improved, regressed, unchanged = compare_metric_changes(
            results, metric
        )

        lines.append(
            f"| {label} | {improved} | {regressed} | {unchanged} |"
        )

    lines.extend([
        "",
        "## Per-Question Ranking Analysis",
        "",
        "| Case | Baseline MRR | Candidate MRR | "
        "Baseline NDCG | Candidate NDCG | "
        "Baseline Top-1 | Candidate Top-1 | Ranking Changed |",
        "|---|---:|---:|---:|---:|---:|---:|---|"
    ])

    for result in results:
        b = result["baseline"]
        c = result["candidate"]

        lines.append(
            f"| {result['case_id']} | "
            f"{b['mrr']:.4f} | {c['mrr']:.4f} | "
            f"{b['ndcg']:.4f} | {c['ndcg']:.4f} | "
            f"{b['top1']} | {c['top1']} | "
            f"{'Yes' if result['ranking_changed'] else 'No'} |"
        )

    lines.extend([
        "",
        "## Ranking Differences",
        ""
    ])

    changed_cases = [
        result for result in results
        if result["ranking_changed"]
    ]

    if not changed_cases:
        lines.append("No ranking order differences were found.")
    else:
        for result in changed_cases:
            lines.extend([
                f"### {result['case_id']}",
                "",
                f"- **{BASELINE}:** "
                f"{', '.join(result['baseline_ranking'])}",
                f"- **{CANDIDATE}:** "
                f"{', '.join(result['candidate_ranking'])}",
                ""
            ])

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- Higher MRR means the first relevant chunk appears earlier.",
        "- Higher NDCG means relevant chunks are ranked more effectively.",
        "- Higher Top-1 accuracy means more questions have a relevant first result.",
        "- Recall measures how many expected relevant chunks were retrieved.",
        "",
        "These metrics evaluate retrieval ranking, not final answer correctness, "
        "citation grounding, or hallucination."
    ])

    REPORT_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )


def main():
    print("\nKAI PRODUCTION RETRIEVAL RANKING EVALUATION")

    cases = parse_log(LOG_FILE)
    results = compare_cases(cases)

    if not results:
        raise RuntimeError(
            "No comparable test cases found. Check the evaluation log format."
        )

    generate_report(results)

    baseline = aggregate(results, "baseline")
    candidate = aggregate(results, "candidate")

    print(f"\nEvaluated cases: {len(results)}")
    print(f"Baseline ({BASELINE}):")
    print(f"  Top-1 Accuracy: {baseline['top1']:.4f}")
    print(f"  MRR:            {baseline['mrr']:.4f}")
    print(f"  NDCG@{CUTOFF}:        {baseline['ndcg']:.4f}")
    print(f"  Recall@{CUTOFF}:      {baseline['recall']:.4f}")

    print(f"\nCandidate ({CANDIDATE}):")
    print(f"  Top-1 Accuracy: {candidate['top1']:.4f}")
    print(f"  MRR:            {candidate['mrr']:.4f}")
    print(f"  NDCG@{CUTOFF}:        {candidate['ndcg']:.4f}")
    print(f"  Recall@{CUTOFF}:      {candidate['recall']:.4f}")

    print(f"\nReport generated: {REPORT_FILE}")


if __name__ == "__main__":
    main()
