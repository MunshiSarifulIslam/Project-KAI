
import json
import math
from pathlib import Path
from statistics import mean

from retrieval.semantic_search import (
    TOP_K,
    calculate_lexical_score,
    cosine_similarity,
    detect_query_aspects,
    detect_chunk_aspects,
    generate_query_embedding,
    select_results_with_aspect_coverage,
)

from retrieval.bm25_search import (
    BM25,
    tokenize,
    expand_query_tokens,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_CASES_PATH = BASE_DIR / "evaluation" / "test_cases.json"
EMBEDDINGS_PATH = BASE_DIR / "knowledge_base" / "embeddings.json"

TOP_K_VALUES = [1, 3, 5, 7]

SEMANTIC_WEIGHT = 0.75
BM25_WEIGHT = 0.25


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_test_cases():

    with TEST_CASES_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        data = json.load(file)

    return data["test_cases"]


def load_chunks():

    with EMBEDDINGS_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        data = json.load(file)

    return data["chunks"]


# ============================================================
# 3. BM25 SCORE NORMALIZATION
# ============================================================

def normalize_bm25_scores(scores: list[float]) -> list[float]:
    """
    Min-max normalize BM25 scores to the range [0, 1].

    This allows BM25 scores to be combined with
    semantic similarity scores.
    """

    if not scores:
        return []

    minimum = min(scores)
    maximum = max(scores)

    if maximum == minimum:
        return [0.0 for _ in scores]

    return [
        (score - minimum) / (maximum - minimum)
        for score in scores
    ]


# ============================================================
# 4. CALCULATE ALL RETRIEVAL SCORES
# ============================================================

def calculate_retrieval_scores(
    question: str,
    chunks: list[dict]
) -> list[dict]:

    print("Generating query embedding...")

    query_vector = generate_query_embedding(question)

    active_aspects = detect_query_aspects(question)

    # --------------------------------------------------------
    # Build BM25 index for the complete Wiki corpus
    # --------------------------------------------------------

    corpus = []

    for chunk in chunks:

        searchable_text = " ".join([
            chunk.get("document_title", ""),
            chunk.get("section_heading", ""),
            chunk.get("content", "")
        ])

        corpus.append(tokenize(searchable_text))

    bm25 = BM25(corpus)

    # --------------------------------------------------------
    # ORIGINAL BM25
    # --------------------------------------------------------

    query_tokens = tokenize(question)

    raw_bm25_scores = [
        bm25.score(query_tokens, index)
        for index in range(len(corpus))
    ]

    normalized_bm25_scores = normalize_bm25_scores(
        raw_bm25_scores
    )

    # --------------------------------------------------------
    # EXPANDED BM25
    # --------------------------------------------------------

    expanded_query_tokens = expand_query_tokens(
        query_tokens
    )

    expanded_bm25_scores = [
        bm25.score(expanded_query_tokens, index)
        for index in range(len(corpus))
    ]

    normalized_expanded_bm25_scores = normalize_bm25_scores(
        expanded_bm25_scores
    )

    # --------------------------------------------------------
    # Calculate scores for every chunk
    # --------------------------------------------------------

    results = []

    for index, chunk in enumerate(chunks):

        semantic_score = cosine_similarity(
            query_vector,
            chunk["embedding"]
        )

        lexical_score = calculate_lexical_score(
            question,
            chunk.get("content", "")
        )

        existing_hybrid_score = (
            0.75 * semantic_score
            + 0.25 * lexical_score
        )

        bm25_score = raw_bm25_scores[index]

        normalized_bm25_score = normalized_bm25_scores[index]

        expanded_bm25_score = expanded_bm25_scores[index]

        normalized_expanded_bm25_score = (
            normalized_expanded_bm25_scores[index]
        )

        semantic_bm25_score = (
            SEMANTIC_WEIGHT * semantic_score
            + BM25_WEIGHT * normalized_bm25_score
        )

        matched_aspects = detect_chunk_aspects(
            chunk,
            active_aspects
        )

        result = chunk.copy()

        result["semantic_score"] = semantic_score
        result["lexical_score"] = lexical_score
        result["ranking_score"] = existing_hybrid_score

        result["bm25_score"] = bm25_score
        result["normalized_bm25_score"] = normalized_bm25_score

        result["expanded_bm25_score"] = expanded_bm25_score
        result["normalized_expanded_bm25_score"] = (
            normalized_expanded_bm25_score
        )

        result["semantic_bm25_score"] = semantic_bm25_score

        result["matched_aspects"] = matched_aspects

        results.append(result)

    return results


# ============================================================
# 5. RETRIEVAL STRATEGIES
# ============================================================

def retrieve_by_strategy(
    scored_chunks: list[dict],
    strategy: str,
    top_k: int
) -> list[dict]:

    results = [
        chunk.copy()
        for chunk in scored_chunks
    ]

    score_fields = {
        "semantic": "semantic_score",
        "hybrid": "ranking_score",
        "bm25": "bm25_score",
        "bm25_expanded": "expanded_bm25_score",
        "semantic_bm25": "semantic_bm25_score",
    }

    if strategy in score_fields:

        score_field = score_fields[strategy]

        results.sort(
            key=lambda item: item[score_field],
            reverse=True
        )

        return results[:top_k]

    if strategy == "aspect_aware":

        return select_results_with_aspect_coverage(
            results,
            top_k
        )

    raise ValueError(
        f"Unknown retrieval strategy: {strategy}"
    )


# ============================================================
# 6. NDCG CALCULATION
# ============================================================

def calculate_ndcg(
    retrieved_chunks: list[dict],
    expected_chunk_ids: list[str],
    k: int
) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain at K.

    Relevant chunks receive a relevance score of 1.
    Non-relevant chunks receive a relevance score of 0.

    DCG gives more importance to relevant chunks
    appearing at higher ranking positions.
    """

    relevant_ids = set(expected_chunk_ids)

    retrieved = retrieved_chunks[:k]

    dcg = 0.0

    for rank, chunk in enumerate(retrieved, start=1):

        relevance = (
            1.0
            if chunk["chunk_id"] in relevant_ids
            else 0.0
        )

        dcg += relevance / math.log2(rank + 1)

    ideal_relevant_count = min(
        k,
        len(relevant_ids)
    )

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


# ============================================================
# 7. METRIC CALCULATIONS
# ============================================================

def calculate_metrics(
    retrieved_chunks: list[dict],
    expected_chunk_ids: list[str],
    expected_documents: list[str],
    k: int
) -> dict:

    retrieved = retrieved_chunks[:k]

    retrieved_ids = [
        item["chunk_id"]
        for item in retrieved
    ]

    retrieved_documents = {
        item.get("document_title")
        for item in retrieved
    }

    relevant_ids = set(expected_chunk_ids)

    relevant_retrieved = [
        chunk_id
        for chunk_id in retrieved_ids
        if chunk_id in relevant_ids
    ]

    # Precision@K
    precision = (
        len(relevant_retrieved) / k
        if k > 0 else 0.0
    )

    # Recall@K
    recall = (
        len(set(relevant_retrieved)) / len(relevant_ids)
        if relevant_ids else 0.0
    )

    # Mean Reciprocal Rank
    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        retrieved_ids, start=1
    ):

        if chunk_id in relevant_ids:

            reciprocal_rank = 1 / rank
            break

    # Hit Rate
    hit_rate = (
        1.0 if relevant_retrieved else 0.0
    )

    # Document Recall
    expected_document_set = set(expected_documents)

    matched_documents = (
        expected_document_set & retrieved_documents
    )

    document_recall = (
        len(matched_documents)
        / len(expected_document_set)
        if expected_document_set else 0.0
    )

    # NDCG@K
    ndcg = calculate_ndcg(
        retrieved_chunks,
        expected_chunk_ids,
        k
    )

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "hit_rate": hit_rate,
        "document_recall": document_recall,
        "ndcg": ndcg,
    }


# ============================================================
# 8. EVALUATE ONE STRATEGY
# ============================================================

def evaluate_strategy(
    strategy: str,
    test_cases: list[dict],
    scored_cases: dict
) -> dict:

    case_results = {
        k: [] for k in TOP_K_VALUES
    }

    print("\n" + "=" * 75)
    print(f"RETRIEVAL STRATEGY: {strategy.upper()}")
    print("=" * 75)

    for test_case in test_cases:

        if not test_case.get(
            "should_be_answerable", True
        ):

            print(
                f"\nSkipping retrieval metrics for "
                f"{test_case['id']} (out of scope)"
            )

            continue

        question = test_case["question"]

        expected_chunk_ids = test_case.get(
            "expected_chunk_ids", []
        )

        expected_documents = test_case.get(
            "expected_source_documents", []
        )

        print(f"\nTest: {test_case['id']}")
        print(f"Question: {question}")

        scored_chunks = scored_cases[test_case["id"]]

        retrieved = retrieve_by_strategy(
            scored_chunks,
            strategy,
            max(TOP_K_VALUES)
        )

        for k in TOP_K_VALUES:

            metrics = calculate_metrics(
                retrieved,
                expected_chunk_ids,
                expected_documents,
                k
            )

            case_results[k].append(metrics)

            print(
                f"  K={k}: "
                f"P={metrics['precision']:.3f}, "
                f"R={metrics['recall']:.3f}, "
                f"MRR={metrics['mrr']:.3f}, "
                f"Hit={metrics['hit_rate']:.3f}, "
                f"DocR={metrics['document_recall']:.3f}, "
                f"NDCG={metrics['ndcg']:.3f}"
            )

    return {
        k: {
            metric: mean(
                item[metric]
                for item in results
            )
            for metric in [
                "precision",
                "recall",
                "mrr",
                "hit_rate",
                "document_recall",
                "ndcg",
            ]
        }
        for k, results in case_results.items()
    }


# ============================================================
# 9. RANKING DIAGNOSTICS
# ============================================================

def display_ranking_diagnostics(
    scored_cases: dict,
    test_cases: list[dict]
):

    strategies = [
        "semantic",
        "hybrid",
        "bm25",
        "bm25_expanded",
        "semantic_bm25",
        "aspect_aware",
    ]

    print("\n")
    print("=" * 100)
    print("RETRIEVAL RANKING DIAGNOSTICS")
    print("=" * 100)

    for test_case in test_cases:

        if not test_case.get(
            "should_be_answerable", True
        ):
            continue

        case_id = test_case["id"]

        expected_ids = set(
            test_case.get("expected_chunk_ids", [])
        )

        print(f"\nTEST CASE: {case_id}")

        print(
            "Expected relevant chunks:",
            sorted(expected_ids)
        )

        scored_chunks = scored_cases[case_id]

        for strategy in strategies:

            retrieved = retrieve_by_strategy(
                scored_chunks,
                strategy,
                7
            )

            print(f"\nStrategy: {strategy.upper()}")

            for rank, chunk in enumerate(
                retrieved, start=1
            ):

                chunk_id = chunk["chunk_id"]

                relevant = (
                    "RELEVANT"
                    if chunk_id in expected_ids
                    else "NOT RELEVANT"
                )

                print(
                    f"  Rank {rank}: "
                    f"{chunk_id} | {relevant}"
                )

    print("\n" + "=" * 100)


# ============================================================
# 10. COMPARISON REPORT
# ============================================================

def display_comparison(all_results: dict):

    print("\n")
    print("=" * 120)
    print("KAI RETRIEVAL STRATEGY COMPARISON")
    print("=" * 120)

    for k in TOP_K_VALUES:

        print(f"\nMETRICS AT K={k}")
        print("-" * 120)

        print(
            f"{'Strategy':<20}"
            f"{'Precision':>12}"
            f"{'Recall':>12}"
            f"{'MRR':>12}"
            f"{'Hit Rate':>12}"
            f"{'Doc Recall':>14}"
            f"{'NDCG':>12}"
        )

        for strategy, results in all_results.items():

            metrics = results[k]

            print(
                f"{strategy:<20}"
                f"{metrics['precision']:>12.3f}"
                f"{metrics['recall']:>12.3f}"
                f"{metrics['mrr']:>12.3f}"
                f"{metrics['hit_rate']:>12.3f}"
                f"{metrics['document_recall']:>14.3f}"
                f"{metrics['ndcg']:>12.3f}"
            )

    print("\n" + "=" * 120)


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("\nKAI RETRIEVAL-ONLY EVALUATION")

    test_cases = load_test_cases()

    chunks = load_chunks()

    print("Test cases:", len(test_cases))
    print("Knowledge chunks:", len(chunks))

    # --------------------------------------------------------
    # Calculate retrieval scores only once per test question.
    # --------------------------------------------------------

    scored_cases = {}

    for test_case in test_cases:

        if not test_case.get(
            "should_be_answerable", True
        ):
            continue

        print(
            f"\nPreparing scores for {test_case['id']}..."
        )

        scored_cases[test_case["id"]] = (
            calculate_retrieval_scores(
                test_case["question"],
                chunks
            )
        )

    # --------------------------------------------------------
    # Display ranking diagnostics.
    # --------------------------------------------------------

    display_ranking_diagnostics(
        scored_cases,
        test_cases
    )

    # --------------------------------------------------------
    # Compare all six retrieval strategies.
    # --------------------------------------------------------

    strategies = [
        "semantic",
        "hybrid",
        "bm25",
        "bm25_expanded",
        "semantic_bm25",
        "aspect_aware",
    ]

    all_results = {}

    for strategy in strategies:

        all_results[strategy] = evaluate_strategy(
            strategy,
            test_cases,
            scored_cases
        )

    # --------------------------------------------------------
    # Display final comparison.
    # --------------------------------------------------------

    display_comparison(all_results)


if __name__ == "__main__":
    main()
