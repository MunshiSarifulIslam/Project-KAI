import ast
import json
import re
from pathlib import Path
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_CASES_PATH = BASE_DIR / "evaluation" / "test_cases.json"
LOG_PATH = BASE_DIR / "evaluation" / "retrieval_expanded_comparison.log"
REPORT_PATH = BASE_DIR / "evaluation" / "retrieval_error_analysis.md"

STRATEGIES = [
    "SEMANTIC",
    "HYBRID",
    "BM25",
    "BM25_EXPANDED",
    "SEMANTIC_BM25",
    "ASPECT_AWARE",
]

TOP_K = 7


# ============================================================
# LOAD INPUTS
# ============================================================

def load_test_cases():
    with TEST_CASES_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)["test_cases"]


def load_log():
    if not LOG_PATH.exists():
        raise FileNotFoundError(f"Evaluation log not found: {LOG_PATH}")

    return LOG_PATH.read_text(encoding="utf-8")


# ============================================================
# PARSE RANKING DIAGNOSTICS
# ============================================================

def parse_ranking_diagnostics(log_text):
    results = {}

    case_pattern = re.compile(
        r"TEST CASE:\s*(RAG-\d+)(.*?)(?=\nTEST CASE:|\n={10,}|\Z)",
        re.DOTALL,
    )

    for case_match in case_pattern.finditer(log_text):
        case_id = case_match.group(1)
        case_text = case_match.group(2)

        expected_match = re.search(
            r"Expected relevant chunks:\s*(\[.*?\])",
            case_text,
        )

        if not expected_match:
            continue

        expected_ids = set(ast.literal_eval(expected_match.group(1)))
        strategy_results = {}

        strategy_pattern = re.compile(
            r"Strategy:\s*([A-Z0-9_]+)(.*?)(?=\nStrategy:|\Z)",
            re.DOTALL,
        )

        for strategy_match in strategy_pattern.finditer(case_text):
            strategy = strategy_match.group(1)

            if strategy not in STRATEGIES:
                continue

            rankings = []

            for rank_match in re.finditer(
                r"Rank\s+(\d+):\s*(\S+)\s*\|\s*(RELEVANT|NOT RELEVANT)",
                strategy_match.group(2),
            ):
                rankings.append({
                    "rank": int(rank_match.group(1)),
                    "chunk_id": rank_match.group(2),
                    "relevant": rank_match.group(3) == "RELEVANT",
                })

            strategy_results[strategy] = rankings

        results[case_id] = {
            "expected_ids": expected_ids,
            "strategies": strategy_results,
        }

    return results


# ============================================================
# CLASSIFY RETRIEVAL ERRORS
# ============================================================

def analyze_strategy(rankings, expected_ids):
    retrieved_ids = {
        item["chunk_id"]
        for item in rankings
    }

    relevant_found = retrieved_ids & expected_ids
    missing_ids = expected_ids - retrieved_ids

    first_relevant_rank = next(
        (
            item["rank"]
            for item in rankings
            if item["relevant"]
        ),
        None,
    )

    errors = []

    if first_relevant_rank is None:
        errors.append("RELEVANT_CHUNK_NOT_IN_TOP_7")
    elif first_relevant_rank > 1:
        errors.append("INCORRECT_TOP_RANKING")

    if missing_ids:
        errors.append("MISSING_RELEVANT_CHUNKS")

    if len(expected_ids) > 1 and len(relevant_found) < len(expected_ids):
        errors.append("INCOMPLETE_MULTI_CHUNK_COVERAGE")

    return {
        "first_relevant_rank": first_relevant_rank,
        "relevant_found": len(relevant_found),
        "expected_count": len(expected_ids),
        "missing_ids": sorted(missing_ids),
        "errors": errors,
    }


# ============================================================
# BUILD ANALYSIS
# ============================================================

def build_analysis(test_cases, parsed_results):
    report = []
    summary = defaultdict(lambda: {
        "cases": 0,
        "top1_misses": 0,
        "missing_chunks": 0,
        "complete_coverage": 0,
    })

    report.append("# KAI Retrieval Error Analysis")
    report.append("")
    report.append("This report analyzes existing retrieval evaluation results.")
    report.append("No embeddings or LLM responses were regenerated.")
    report.append("")

    for test_case in test_cases:
        case_id = test_case["id"]

        if not test_case.get("should_be_answerable", True):
            continue

        case_result = parsed_results.get(case_id)

        if not case_result:
            report.append(f"## {case_id}")
            report.append("**Warning:** No ranking diagnostics found in log.")
            report.append("")
            continue

        expected_ids = case_result["expected_ids"]

        report.append(f"## {case_id}: {test_case['question']}")
        report.append("")
        report.append(
            f"Expected relevant chunks: {len(expected_ids)}"
        )
        report.append("")

        for strategy in STRATEGIES:
            rankings = case_result["strategies"].get(strategy)

            if not rankings:
                report.append(f"### {strategy}")
                report.append("Ranking data not found.")
                report.append("")
                continue

            analysis = analyze_strategy(rankings, expected_ids)

            stats = summary[strategy]
            stats["cases"] += 1

            if analysis["first_relevant_rank"] != 1:
                stats["top1_misses"] += 1

            if analysis["missing_ids"]:
                stats["missing_chunks"] += 1
            else:
                stats["complete_coverage"] += 1

            first_rank = analysis["first_relevant_rank"]
            first_rank_text = (
                str(first_rank) if first_rank is not None else "Not found"
            )

            report.append(f"### {strategy}")
            report.append(f"- First relevant chunk rank: {first_rank_text}")
            report.append(
                f"- Relevant chunks retrieved: "
                f"{analysis['relevant_found']}/{analysis['expected_count']}"
            )

            report.append(
                f"- Missing relevant chunks: "
                f"{', '.join(analysis['missing_ids']) if analysis['missing_ids'] else 'None'}"
            )

            report.append(
                f"- Error categories: "
                f"{', '.join(analysis['errors']) if analysis['errors'] else 'None'}"
            )

            report.append("")
        
        # Compare Semantic and Expanded BM25 directly.
        semantic = case_result["strategies"].get("SEMANTIC", [])
        expanded = case_result["strategies"].get("BM25_EXPANDED", [])

        if semantic and expanded:
            semantic_analysis = analyze_strategy(semantic, expected_ids)
            expanded_analysis = analyze_strategy(expanded, expected_ids)

            report.append("### Semantic vs Expanded BM25")

            report.append(
                f"- Semantic first relevant rank: "
                f"{semantic_analysis['first_relevant_rank']}"
            )
            report.append(
                f"- Expanded BM25 first relevant rank: "
                f"{expanded_analysis['first_relevant_rank']}"
            )
            report.append(
                f"- Semantic coverage: "
                f"{semantic_analysis['relevant_found']}/{len(expected_ids)}"
            )
            report.append(
                f"- Expanded BM25 coverage: "
                f"{expanded_analysis['relevant_found']}/{len(expected_ids)}"
            )
            report.append("")

    # ========================================================
    # AGGREGATE SUMMARY
    # ========================================================

    report.append("# Aggregate Strategy Error Summary")
    report.append("")
    report.append(
        "| Strategy | Cases | Top-1 misses | Missing relevant chunks | Complete coverage |"
    )
    report.append(
        "|---|---:|---:|---:|---:|"
    )

    for strategy in STRATEGIES:
        stats = summary[strategy]

        report.append(
            f"| {strategy} "
            f"| {stats['cases']} "
            f"| {stats['top1_misses']} "
            f"| {stats['missing_chunks']} "
            f"| {stats['complete_coverage']} |"
        )

    report.append("")
    report.append("# Interpretation")
    report.append("")
    report.append(
        "- A top-1 miss means the first retrieved chunk was not relevant."
    )
    report.append(
        "- Missing relevant chunks means at least one expected chunk "
        "was absent from the top 7."
    )
    report.append(
        "- Complete coverage means every expected chunk appeared in the top 7."
    )
    report.append(
        "- These categories describe observed ranking behavior; "
        "they do not independently prove the underlying cause."
    )
    report.append("")

    return "\n".join(report)


# ============================================================
# MAIN
# ============================================================

def main():
    print("\nKAI RETRIEVAL ERROR ANALYSIS")
    print("=" * 60)

    test_cases = load_test_cases()
    log_text = load_log()

    parsed_results = parse_ranking_diagnostics(log_text)

    print("Test cases loaded:", len(test_cases))
    print("Cases with ranking diagnostics:", len(parsed_results))

    report = build_analysis(test_cases, parsed_results)

    REPORT_PATH.write_text(report, encoding="utf-8")

    print("\nAnalysis completed.")
    print("Report saved to:", REPORT_PATH)

    if not parsed_results:
        raise ValueError(
            "No ranking diagnostics were parsed. "
            "Check the evaluation log format."
        )


if __name__ == "__main__":
    main()
