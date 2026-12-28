from evaluation.compare_bm25_rrf import build_query_variants, compare_cases, render_report
from unittest.mock import patch


def test_variants_are_bounded_and_repeatable():
    variants = build_query_variants("Authentication tokens", limit=2)
    assert len(variants) == 2
    assert len(set(variants)) == 2
    assert variants == build_query_variants("Authentication tokens", limit=2)
    assert build_query_variants("Authentication tokens", limit=0) == []


def test_comparison_skips_unanswerable_and_uses_both_routes():
    cases = [
        {"id": "RAG-001", "question": "Authentication tokens",
         "expected_chunk_ids": ["chunk-1"], "should_be_answerable": True},
        {"id": "RAG-004", "question": "Weather",
         "expected_chunk_ids": [], "should_be_answerable": False},
    ]
    with patch(
        "evaluation.compare_bm25_rrf.retrieve_knowledge",
        return_value=[{"chunk_id": "chunk-1"}],
    ) as retrieve:
        results = compare_cases(cases)
    assert len(results) == 1
    assert results[0]["baseline"]["recall"] == 1
    assert results[0]["candidate"]["recall"] == 1
    assert [call.kwargs["retrieval_strategy"] for call in retrieve.call_args_list] == [
        "bm25_expanded", "bm25_rrf",
    ]
    assert "No Gemini calls" in render_report(results)


if __name__ == "__main__":
    test_variants_are_bounded_and_repeatable()
    test_comparison_skips_unanswerable_and_uses_both_routes()
    print("BM25 RRF comparison tests passed.")
