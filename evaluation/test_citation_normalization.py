from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from generation.answer_generator import normalize_citation_format
from evaluation.evaluate_rag import evaluate_citations
from generation import answer_generator


def test_source_prefixed_group_is_normalized_to_supported_citations():
    answer = normalize_citation_format(
        "The cookie is host scoped [Source S1, S4]."
    )

    assert answer == "The cookie is host scoped [S1], [S4]."

    result = evaluate_citations(
        answer,
        [{"source_id": "S1"}, {"source_id": "S4"}],
        require_citation=True,
    )
    assert result["passed"]
    assert result["used"] == ["S1", "S4"]


def test_colon_source_prefix_is_normalized_for_single_and_grouped_citations():
    answer = normalize_citation_format(
        "The access token lifetime is 15 minutes [Source: S1]. "
        "The session is cookie based [Sources: S2, S4]. "
        "The runbook is required (Source S3)."
    )

    assert answer == (
        "The access token lifetime is 15 minutes [S1]. "
        "The session is cookie based [S2], [S4]. "
        "The runbook is required [S3]."
    )

    result = evaluate_citations(
        answer,
        [
            {"source_id": "S1"},
            {"source_id": "S2"},
            {"source_id": "S3"},
            {"source_id": "S4"},
        ],
        require_citation=True,
    )
    assert result["passed"]
    assert result["used"] == ["S1", "S2", "S3", "S4"]


def test_existing_citation_format_is_preserved():
    answer = "Access tokens use short TTLs [S2]."
    assert normalize_citation_format(answer) == answer


def test_generate_answer_returns_normalized_citations():
    chunk = {
        "document_title": "Token Storage",
        "section_heading": "BFF sessions",
        "chunk_id": "test-token-storage",
        "source_url": "https://example.test/wiki/token-storage",
        "content": "The BFF stores tokens in Redis.",
    }

    with (
        patch.object(answer_generator, "retrieve_knowledge", return_value=[chunk]),
        patch.object(answer_generator, "verify_answer", return_value={
            "supported": True, "question_coverage": "full", "missing_parts": [], "issues": [],
        }),
        patch.object(
            answer_generator,
            "generate_content",
            return_value=SimpleNamespace(
                text="The BFF stores tokens in Redis [Source S1]."
            ),
        ),
        redirect_stdout(StringIO()),
    ):
        result = answer_generator.generate_answer(
            "Where are tokens stored?",
            top_k=1,
        )

    assert result["answer"] == "The BFF stores tokens in Redis [S1]."
    assert evaluate_citations(
        result["answer"],
        result["sources"],
        require_citation=True,
    )["passed"]


test_source_prefixed_group_is_normalized_to_supported_citations()
test_existing_citation_format_is_preserved()
test_generate_answer_returns_normalized_citations()
print("Citation normalization tests passed.")
