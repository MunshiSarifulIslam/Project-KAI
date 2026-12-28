from types import SimpleNamespace
import json
from unittest.mock import patch

from generation import answer_generator
from generation.answer_quality import (
    ABSTENTION, PARTIAL_NOTICE, UNAVAILABLE, check_citation_coverage,
)
from generation.evidence_verifier import validate_verification, verify_answer


SOURCES = [{"source_id": "S1", "content": "The BFF stores tokens in Redis."}]
ANSWER = "The BFF stores tokens in Redis [S1]."
SUPPORTED = {
    "supported": True, "question_coverage": "full", "missing_parts": [], "issues": [],
}
UNSUPPORTED = {
    "supported": False, "question_coverage": "partial",
    "missing_parts": ["Token expiry"], "issues": [{"index": 0, "label": "unsupported"}],
}


def test_verifier_requires_valid_excerpts_from_the_cited_sources():
    segments = [ANSWER]
    result = {
        "checks": [{"index": 0, "label": "supported", "evidence": [
            {"source_id": "S1", "excerpt_index": 0},
        ]}],
        "all_content_supported": True, "question_coverage": "full", "missing_parts": [],
    }
    assert validate_verification(result, segments, SOURCES)["supported"]
    for evidence in (
        [],
        [{"source_id": "S2", "excerpt_index": 0}],
        [{"source_id": "S1", "excerpt_index": 9}],
        [{"source_id": "S1", "excerpt_index": True}],
    ):
        invalid = dict(result, checks=[dict(result["checks"][0], evidence=evidence)])
        try:
            validate_verification(invalid, segments, SOURCES)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid evidence was accepted")


def test_verifier_rejects_missing_or_duplicate_checks():
    result = {
        "checks": [{"index": 0, "label": "unsupported", "evidence": []}] * 2,
        "all_content_supported": False, "question_coverage": "partial",
        "missing_parts": ["Expiry"],
    }
    try:
        validate_verification(result, [ANSWER, ANSWER], SOURCES)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate checks were accepted")


def test_verifier_retries_invalid_references_once():
    verdict = {
        "checks": [{"index": 0, "label": "supported", "evidence": [
            {"source_id": "S1", "excerpt_index": 9},
        ]}],
        "all_content_supported": True, "question_coverage": "full", "missing_parts": [],
    }
    corrected = json.loads(json.dumps(verdict))
    corrected["checks"][0]["evidence"][0]["excerpt_index"] = 0
    with patch("generation.evidence_verifier.generate_content", side_effect=[
        SimpleNamespace(text=json.dumps(verdict)),
        SimpleNamespace(text=json.dumps(corrected)),
    ]) as generate:
        assert verify_answer("Where?", ANSWER, SOURCES, "test-model")["supported"]
    assert generate.call_count == 2
    assert "reference_correction" in json.loads(generate.call_args.kwargs["prompt"])


def test_partial_answer_keeps_supported_information_and_marks_gap():
    verdict = dict(SUPPORTED, question_coverage="partial", missing_parts=["Expiry"])
    with patch.object(answer_generator, "verify_answer", return_value=verdict):
        answer, diagnostic = answer_generator.enforce_evidence(
            "Where are tokens stored and when do they expire?", ANSWER,
            SOURCES, "prompt", check_citation_coverage(ANSWER, SOURCES),
        )
    assert answer == ANSWER + "\n\n" + PARTIAL_NOTICE
    assert diagnostic["status"] == "partial"


def test_unsupported_draft_is_repaired_and_reverified():
    with (
        patch.object(answer_generator, "verify_answer", side_effect=[UNSUPPORTED, SUPPORTED]) as verify,
        patch.object(answer_generator, "generate_content", return_value=SimpleNamespace(text=ANSWER)),
    ):
        answer, diagnostic = answer_generator.enforce_evidence(
            "Where are tokens stored?", "Tokens live in cookies [S1].",
            SOURCES, "prompt", {"passed": True},
        )
    assert answer == ANSWER
    assert diagnostic["repair_selected"]
    assert verify.call_count == 2


def test_refresh_evidence_repair_identifies_the_flagged_sentence():
    draft = "The BFF refreshes tokens hourly [S1]."
    fixed = "The BFF refreshes tokens below 120 seconds [S1]."
    sources = [{"source_id": "S1", "content": "The BFF refreshes tokens below 120 seconds."}]
    with (
        patch.object(answer_generator, "verify_answer", side_effect=[UNSUPPORTED, SUPPORTED]) as verify,
        patch.object(answer_generator, "generate_content", return_value=SimpleNamespace(
            text="Here is the refresh process.\n* " + fixed,
        )) as repair,
    ):
        answer, diagnostic = answer_generator.enforce_evidence(
            "How does automatic token refresh work?", draft, sources, "prompt", {"passed": True},
        )
    assert answer == "* " + fixed and diagnostic["repair_selected"]
    assert verify.call_count == 2
    assert verify.call_args.args[1] == answer
    assert json.dumps({"index": 0, "label": "unsupported", "text": draft}) in repair.call_args.kwargs["prompt"]


def test_failed_verification_never_returns_unverified_draft():
    for verdict, expected in (
        (RuntimeError("service unavailable"), UNAVAILABLE),
        (dict(SUPPORTED, question_coverage="none", missing_parts=["Storage"]), ABSTENTION),
    ):
        with patch.object(answer_generator, "verify_answer", side_effect=[verdict]):
            answer, diagnostic = answer_generator.enforce_evidence(
                "Where?", ANSWER, SOURCES, "prompt", {"passed": True},
            )
        assert answer == expected
        assert diagnostic["status"] in {"verification_unavailable", "insufficient_evidence"}

    with (
        patch.object(answer_generator, "verify_answer", side_effect=[UNSUPPORTED, UNSUPPORTED]),
        patch.object(answer_generator, "generate_content", return_value=SimpleNamespace(text=ANSWER)),
    ):
        answer, diagnostic = answer_generator.enforce_evidence(
            "Where?", ANSWER, SOURCES, "prompt", {"passed": True},
        )
    assert answer == ABSTENTION
    assert diagnostic["verification_attempts"] == 2


if __name__ == "__main__":
    test_verifier_requires_valid_excerpts_from_the_cited_sources()
    test_verifier_rejects_missing_or_duplicate_checks()
    test_verifier_retries_invalid_references_once()
    test_partial_answer_keeps_supported_information_and_marks_gap()
    test_unsupported_draft_is_repaired_and_reverified()
    test_refresh_evidence_repair_identifies_the_flagged_sentence()
    test_failed_verification_never_returns_unverified_draft()
    print("Evidence verifier tests passed.")
