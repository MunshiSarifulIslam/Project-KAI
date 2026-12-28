from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from core.access_control import filter_chunks_by_document_access
from retrieval.bm25_search import rank_chunks_bm25
from generation import answer_generator
from retrieval import bm25_search


def test_access_filter_keeps_only_allowed_documents():
    chunks = [
        {"document_id": "doc-a", "chunk_id": "a"},
        {"document_id": "doc-b", "chunk_id": "b"},
        {"chunk_id": "no-document-id"},
    ]

    result = filter_chunks_by_document_access(chunks, {"doc-b"})
    assert [chunk["chunk_id"] for chunk in result] == ["b"]


def test_empty_access_list_fails_closed():
    chunks = [{"document_id": "doc-a", "chunk_id": "a"}]
    assert filter_chunks_by_document_access(chunks, set()) == []


def test_bm25_filters_before_ranking_and_top_k():
    chunks = [
        {
            "document_id": "private-doc",
            "chunk_id": "private",
            "document_title": "Token storage policy",
            "section_heading": "Token storage",
            "content": "Tokens are stored in Redis.",
        },
        {
            "document_id": "allowed-doc",
            "chunk_id": "allowed",
            "document_title": "Token storage overview",
            "section_heading": "Token storage",
            "content": "The BFF stores tokens in Redis.",
        },
    ]

    result = rank_chunks_bm25(
        "Where are tokens stored?",
        chunks,
        top_k=1,
        allowed_document_ids={"allowed-doc"},
    )
    assert [chunk["chunk_id"] for chunk in result] == ["allowed"]


def test_generate_answer_returns_only_allowed_document_sources():
    chunks = [
        {
            "document_id": "private-doc",
            "chunk_id": "private",
            "document_title": "Private Token Storage",
            "section_heading": "Storage",
            "source_url": "https://example.test/private",
            "content": "The token is stored in the private store.",
        },
        {
            "document_id": "allowed-doc",
            "chunk_id": "allowed",
            "document_title": "Allowed Token Storage",
            "section_heading": "Storage",
            "source_url": "https://example.test/allowed",
            "content": "The BFF stores tokens in Redis.",
        },
    ]

    with (
        patch.object(bm25_search, "load_chunks", return_value=chunks),
        patch.object(answer_generator, "verify_answer", return_value={
            "supported": True, "question_coverage": "full", "missing_parts": [], "issues": [],
        }),
        patch.object(
            answer_generator,
            "generate_content",
            return_value=SimpleNamespace(text="Tokens are stored in Redis [S1]."),
        ),
        redirect_stdout(StringIO()),
    ):
        result = answer_generator.generate_answer(
            "Where are tokens stored?",
            top_k=2,
            retrieval_strategy="bm25_expanded",
            allowed_document_ids={"allowed-doc"},
        )

    assert len(result["sources"]) == 1
    assert result["sources"][0]["document_title"] == "Allowed Token Storage"
    assert "Private Token Storage" not in result["answer"]


def test_empty_allow_list_returns_without_calling_generation_model():
    chunks = [{
        "document_id": "private-doc",
        "chunk_id": "private",
        "document_title": "Private Token Storage",
        "section_heading": "Storage",
        "source_url": "https://example.test/private",
        "content": "The token is stored in the private store.",
    }]

    with (
        patch.object(bm25_search, "load_chunks", return_value=chunks),
        patch.object(
            answer_generator,
            "generate_content",
            side_effect=AssertionError(
                "Generation must not run when no document is allowed."
            ),
        ) as generate,
        redirect_stdout(StringIO()),
    ):
        result = answer_generator.generate_answer(
            "Where are tokens stored?",
            retrieval_strategy="bm25_expanded",
            allowed_document_ids=set(),
        )

    assert result["sources"] == []
    assert "could not find relevant information" in result["answer"].lower()
    generate.assert_not_called()


test_access_filter_keeps_only_allowed_documents()
test_empty_access_list_fails_closed()
test_bm25_filters_before_ranking_and_top_k()
test_generate_answer_returns_only_allowed_document_sources()
test_empty_allow_list_returns_without_calling_generation_model()
print("Document access filter tests passed.")
