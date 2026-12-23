from unittest.mock import patch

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


test_expanded_bm25_strategy_routes_to_production_expansion()
test_bm25_alias_remains_supported()
test_rag_evaluator_passes_runtime_retrieval_settings()
print("Retrieval strategy configuration tests passed.")
