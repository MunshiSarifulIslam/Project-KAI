from types import SimpleNamespace
from unittest.mock import patch

from generation.answer_quality import check_citation_coverage
from generation import answer_generator
from generation.answer_quality import ABSTENTION, remove_uncited_lead


SOURCES = [{"source_id": "S1"}, {"source_id": "S2"}]


def test_checks_each_sentence_and_list_item():
    result = check_citation_coverage(
        "## Storage\nTokens live in Redis. [S1] The browser uses a cookie.\n"
        "* Session expiry is 15 minutes [S2].\n* Rotation uses a lock.",
        SOURCES,
    )
    assert result["segments_checked"] == 4
    assert result["uncited_segments"] == [
        "The browser uses a cookie.", "Rotation uses a lock.",
    ]
    assert not result["passed"]


def test_grouped_citations_and_invalid_ids():
    result = check_citation_coverage("A rule applies [S1, S2]. Another rule [S9].", SOURCES)
    assert result["invalid_source_ids"] == ["S9"]
    assert result["uncited_segments"] == []
    assert not result["passed"]


def test_abstention_and_table_headers_are_not_claims():
    result = check_citation_coverage(
        "The provided Wiki context does not contain enough information to answer this question.\n"
        "| Tier | SLA |\n| --- | --- |\n| Sev-1 | 5 minutes [S1] |",
        SOURCES,
    )
    assert result["passed"]
    assert result["segments_checked"] == 1


def test_section_labels_and_list_introductions_do_not_require_citations():
    result = check_citation_coverage(
        "The following rules are organized by category and scope:\n"
        "### Storage\n**Token policies**\n* Tokens use Redis [S1].",
        SOURCES,
    )
    assert result["passed"]
    assert result["segments_checked"] == 1


def test_remove_uncited_intro_preserves_cited_body_and_scoped_leads():
    body = "### Flow\n* Tokens live in Redis [S1]."
    assert remove_uncited_lead("Here is the flow.\n\n" + body) == body
    scoped = "Only Tier-1 services require approval:\n* Approval is mandatory [S1]."
    assert remove_uncited_lead(scoped) == scoped
    cited = "Tokens live in Redis [S1].\n\n" + body
    assert remove_uncited_lead(cited) == cited


def test_generation_repairs_missing_citation_once():
    chunks = [{"chunk_id": "c1", "content": "Tokens live in Redis."}]
    with (
        patch.object(answer_generator, "retrieve_knowledge", return_value=chunks),
        patch.object(answer_generator, "verify_answer", return_value={
            "supported": True, "question_coverage": "full", "missing_parts": [], "issues": [],
        }),
        patch.object(answer_generator, "generate_content", side_effect=[
            SimpleNamespace(text="Tokens live in Redis."),
            SimpleNamespace(text="Tokens live in Redis [S1]."),
        ]) as generate,
    ):
        result = answer_generator.generate_answer("Where are tokens stored?")
    assert generate.call_count == 2
    assert result["citation_coverage"]["passed"]
    assert result["citation_coverage"]["repair_selected"]
    assert result["answer"] == "Tokens live in Redis [S1]."


def test_failed_or_worse_citation_repair_abstains():
    chunks = [{"chunk_id": "c1", "content": "Tokens live in Redis."}]
    for second in (RuntimeError("service unavailable"), SimpleNamespace(text="No citation [S9].")):
        with (
            patch.object(answer_generator, "retrieve_knowledge", return_value=chunks),
            patch.object(answer_generator, "generate_content", side_effect=[
                SimpleNamespace(text="Tokens live in Redis."), second,
            ]),
        ):
            result = answer_generator.generate_answer("Where are tokens stored?")
        assert result["answer"] == ABSTENTION
        assert result["citation_coverage"]["repair_attempted"]
        assert not result["citation_coverage"]["repair_selected"]
        assert result["grounding"]["status"] == "unsupported"


def test_refresh_repair_removes_uncited_intro_and_verifies_cited_steps():
    chunks = [{"chunk_id": "c1", "content": "The gateway refreshes tokens below 120 seconds."}]
    claim = "The gateway refreshes tokens below 120 seconds [S1]."
    with (
        patch.object(answer_generator, "retrieve_knowledge", return_value=chunks),
        patch.object(answer_generator, "generate_content", side_effect=[
            SimpleNamespace(text="The gateway refreshes tokens below 120 seconds."),
            SimpleNamespace(text="Here is the refresh sequence.\n\n* " + claim),
        ]) as generate,
        patch.object(answer_generator, "verify_answer", return_value={
            "supported": True, "question_coverage": "full", "missing_parts": [], "issues": [],
        }) as verify,
    ):
        result = answer_generator.generate_answer("How does automatic refresh work?")
    assert generate.call_count == 2
    verify.assert_called_once()
    assert result["answer"] == "* " + claim
    assert result["citation_coverage"]["draft_uncited_count"] == 1
    assert result["citation_coverage"]["pre_verification_uncited_count"] == 0
    assert result["grounding"]["status"] == "verified"


if __name__ == "__main__":
    test_checks_each_sentence_and_list_item()
    test_grouped_citations_and_invalid_ids()
    test_abstention_and_table_headers_are_not_claims()
    test_section_labels_and_list_introductions_do_not_require_citations()
    test_remove_uncited_intro_preserves_cited_body_and_scoped_leads()
    test_generation_repairs_missing_citation_once()
    test_refresh_repair_removes_uncited_intro_and_verifies_cited_steps()
    test_failed_or_worse_citation_repair_abstains()
    print("Answer quality tests passed.")
