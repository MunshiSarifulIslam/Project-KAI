
import sys
import json
from pathlib import Path

# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# 2. IMPORTS
# ============================================================

from retrieval.bm25_search import rank_chunks_bm25
from evaluation.evaluate_retrieval import calculate_metrics

# ============================================================
# 3. LOAD KNOWLEDGE BASE CHUNKS
# ============================================================

EMBEDDINGS_FILE = (
    PROJECT_ROOT / "knowledge_base" / "embeddings.json"
)

with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as file:
    embedding_data = json.load(file)

# IMPORTANT:
# This assumes the embeddings JSON contains a top-level
# "chunks" field. If your existing loader uses another key,
# use that same key here.
chunks = embedding_data["chunks"]

# ============================================================
# 4. LOAD EVALUATION TEST CASES
# ============================================================

TEST_CASES_FILE = (
    PROJECT_ROOT / "evaluation" / "test_cases.json"
)

with open(TEST_CASES_FILE, "r", encoding="utf-8") as file:
    test_data = json.load(file)

test_cases = test_data["test_cases"]

# Only answerable test cases are used for retrieval metrics.
answerable_cases = [
    case
    for case in test_cases
    if case.get("should_be_answerable", True)
]

# ============================================================
# 5. BM25 COMPARISON
# ============================================================

TOP_K = 7

results = {
    "Original BM25": [],
    "Expanded BM25": []
}

print("\n" + "=" * 75)
print("BM25 RETRIEVAL COMPARISON")
print("=" * 75)

print(f"Total test cases: {len(test_cases)}")
print(f"Answerable test cases: {len(answerable_cases)}")
print(f"Top K: {TOP_K}")

# ============================================================
# 6. RUN ORIGINAL AND EXPANDED BM25
# ============================================================

for case in answerable_cases:

    question = case["question"]

    expected_chunk_ids = case.get(
        "expected_chunk_ids", []
    )

    expected_documents = case.get(
        "expected_source_documents", []
    )

    for strategy, use_expansion in [
        ("Original BM25", False),
        ("Expanded BM25", True)
    ]:

        retrieved = rank_chunks_bm25(
            question,
            chunks,
            top_k=TOP_K,
            use_query_expansion=use_expansion
        )

        # Calculate retrieval metrics using the existing evaluator.
        metrics = calculate_metrics(
            retrieved,
            expected_chunk_ids,
            expected_documents,
            TOP_K
        )

        results[strategy].append(metrics)

        # Identify the ranks of expected relevant chunks.
        relevant_ranks = [
            rank
            for rank, item in enumerate(retrieved, start=1)
            if item.get("chunk_id") in expected_chunk_ids
        ]

        retrieved_expected_count = len(
            set(
                item.get("chunk_id")
                for item in retrieved[:TOP_K]
            ).intersection(expected_chunk_ids)
        )

        print(f"\n{case['id']} | {strategy}")
        print(f"Question: {question}")
        print(f"Relevant ranks: {relevant_ranks}")

        print(
            f"Expected chunks retrieved: "
            f"{retrieved_expected_count}"
            f"/{len(expected_chunk_ids)}"
        )


        # ----------------------------------------------------
        # Detailed ranking inspection for selected test cases
        # ----------------------------------------------------

        if case["id"] in {"RAG-001", "RAG-008", "RAG-013"}:

            print("\n" + "=" * 75)
            print(
                f"DETAILED RETRIEVAL: "
                f"{case['id']} | {strategy}"
            )
            print("=" * 75)

            for rank, item in enumerate(retrieved, start=1):

                print(f"\nRank: {rank}")
                print(f"BM25 Score: {item.get('bm25_score', 0):.4f}")
                print(f"Chunk ID: {item.get('chunk_id', 'N/A')}")
                print(
                    f"Document: "
                    f"{item.get('document_title', 'N/A')}"
                )
                print(
                    f"Section: "
                    f"{item.get('section_heading', 'N/A')}"
                )

                expected = (
                    "RELEVANT"
                    if item.get("chunk_id") in expected_chunk_ids
                    else "NOT RELEVANT"
                )

                print(f"Expected relevance: {expected}")

                content = item.get("content", "")
                print(f"Content: {content[:400]}")

                print("-" * 60)


# ============================================================
# 7. AGGREGATE METRICS
# ============================================================

print("\n\n" + "=" * 75)
print("AGGREGATE METRICS")
print("=" * 75)

metric_names = [
    "precision",
    "recall",
    "mrr",
    "hit_rate",
    "document_recall",
    "ndcg"
]

for strategy, case_results in results.items():

    print("\n" + "-" * 50)
    print(strategy)
    print("-" * 50)

    if not case_results:
        print("No evaluation results available.")
        continue

    for metric_name in metric_names:

        values = [
            result[metric_name]
            for result in case_results
        ]

        average = sum(values) / len(values)

        print(f"{metric_name.upper():<20}: {average:.4f}")

# ============================================================
# 8. FINAL COMPARISON
# ============================================================

print("\n\n" + "=" * 75)
print("ORIGINAL VS EXPANDED BM25")
print("=" * 75)

for metric_name in metric_names:

    original_values = [
        result[metric_name]
        for result in results["Original BM25"]
    ]

    expanded_values = [
        result[metric_name]
        for result in results["Expanded BM25"]
    ]

    if not original_values or not expanded_values:
        continue

    original_average = (
        sum(original_values) / len(original_values)
    )

    expanded_average = (
        sum(expanded_values) / len(expanded_values)
    )

    difference = expanded_average - original_average

    print(
        f"{metric_name.upper():<20}: "
        f"Original={original_average:.4f} | "
        f"Expanded={expanded_average:.4f} | "
        f"Difference={difference:+.4f}"
    )

print("\n" + "=" * 75)
print("BM25 COMPARISON COMPLETED")
print("=" * 75)
