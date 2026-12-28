from unittest.mock import patch
from types import SimpleNamespace

from generation import answer_generator
from evaluation import evaluate_rag
from core.runtime_config import RetrievalSettings


def test_expanded_bm25_strategy_routes_to_production_expansion():
    expected = [{"chunk_id": "expanded-result"}]

    with patch.object(
        answer_generator,
        "search_knowledge_bm25",
        return_value=expected,
    ) as search:
        result = answer_generator.retrieve_knowledge(
            "How do canary rollouts work?",
            top_k=5,
            retrieval_strategy="bm25_expanded",
        )

    assert result == expected
    search.assert_called_once_with(
        question="How do canary rollouts work?",
        top_k=5,
        allowed_document_ids=None,
    )


def test_bm25_alias_remains_supported():
    expected = [{"chunk_id": "expanded-result"}]

    with patch.object(
        answer_generator,
        "search_knowledge_bm25",
        return_value=expected,
    ) as search:
        result = answer_generator.retrieve_knowledge(
            "How do canary rollouts work?",
            retrieval_strategy="bm25",
        )

    assert result == expected
    search.assert_called_once()


def test_expanded_strategy_ignores_suggestions_and_preserves_access_filter():
    allowed = {"DOC-1"}
    expected = [{"chunk_id": "single"}]
    with (
        patch.object(answer_generator, "search_knowledge_bm25", return_value=expected) as search,
        patch.object(answer_generator, "retrieve_multi_query_bm25") as multi,
    ):
        result = answer_generator.retrieve_knowledge(
            "Question", top_k=3, retrieval_strategy="bm25_expanded",
            search_queries=["suggestion"], allowed_document_ids=allowed,
        )
    assert result == expected
    search.assert_called_once_with(
        question="Question", top_k=3, allowed_document_ids=allowed,
    )
    multi.assert_not_called()


def test_rrf_strategy_passes_queries_and_access_filter():
    allowed = {"DOC-1"}
    expected = [{"chunk_id": "fused"}]
    with patch.object(
        answer_generator, "retrieve_multi_query_bm25", return_value=expected,
    ) as multi:
        result = answer_generator.retrieve_knowledge(
            "Question", top_k=3, retrieval_strategy="bm25_rrf",
            search_queries=["suggestion"], allowed_document_ids=allowed,
        )
    assert result == expected
    multi.assert_called_once_with(
        question="Question", search_queries=["suggestion"], top_k=3,
        allowed_document_ids=allowed,
    )


def test_rrf_without_suggestions_uses_original_question():
    with patch.object(
        answer_generator, "retrieve_multi_query_bm25", return_value=[],
    ) as multi:
        answer_generator.retrieve_knowledge("Question", retrieval_strategy="bm25_rrf")
    multi.assert_called_once_with(
        question="Question", search_queries=[], top_k=answer_generator.TOP_K,
        allowed_document_ids=None,
    )


def test_rrf_deduplicates_queries_and_forwards_access_to_every_search():
    allowed = {"DOC-1"}
    rankings = [
        [{"chunk_id": "a", "bm25_score": 2}, {"chunk_id": "b", "bm25_score": 1}],
        [{"chunk_id": "b", "bm25_score": 3}, {"chunk_id": "a", "bm25_score": 1}],
    ]
    with patch.object(
        answer_generator, "search_knowledge_bm25", side_effect=rankings,
    ) as search:
        chunks = answer_generator.retrieve_multi_query_bm25(
            "Question", [" question ", "Variant"], top_k=2,
            allowed_document_ids=allowed,
        )
    assert search.call_count == 2
    assert all(call.kwargs["allowed_document_ids"] is allowed for call in search.call_args_list)
    assert {chunk["chunk_id"] for chunk in chunks} == {"a", "b"}
    assert all(len(chunk["matched_queries"]) == 2 for chunk in chunks)
    assert next(chunk for chunk in chunks if chunk["chunk_id"] == "b")["bm25_score"] == 3


def test_rag_evaluator_passes_runtime_retrieval_settings():
    expected = {"answer": "answer", "sources": []}

    with (
        patch.object(
            evaluate_rag,
            "load_retrieval_settings",
            return_value=RetrievalSettings("bm25_expanded", 5),
        ),
        patch.object(
            evaluate_rag,
            "generate_answer",
            return_value=expected,
        ) as generate,
    ):
        result = evaluate_rag.generate_evaluation_answer("Test question")

    assert result == expected
    generate.assert_called_once_with(
        "Test question",
        top_k=5,
        retrieval_strategy="bm25_expanded",
    )


def test_rrf_evaluation_uses_application_query_analysis():
    with (
        patch("main.analyze_query", return_value=SimpleNamespace(search_queries=["variant"])) as analyze,
        patch.object(evaluate_rag, "generate_answer", return_value={}) as generate,
    ):
        evaluate_rag.generate_evaluation_answer("Question", RetrievalSettings("bm25_rrf", 5))
    analyze.assert_called_once_with("Question")
    generate.assert_called_once_with(
        "Question", top_k=5, retrieval_strategy="bm25_rrf", search_queries=["variant"],
    )


test_expanded_bm25_strategy_routes_to_production_expansion()
test_bm25_alias_remains_supported()
test_expanded_strategy_ignores_suggestions_and_preserves_access_filter()
test_rrf_strategy_passes_queries_and_access_filter()
test_rrf_without_suggestions_uses_original_question()
test_rrf_deduplicates_queries_and_forwards_access_to_every_search()
test_rag_evaluator_passes_runtime_retrieval_settings()
test_rrf_evaluation_uses_application_query_analysis()
print("Retrieval strategy configuration tests passed.")
