from evaluation.evaluate_rag import (
    build_evaluation_summary,
    has_semantic_quota_failure,
    semantic_judge_failure_reason,
    select_test_cases,
)


CASES = [
    {"id": "RAG-001", "question": "First"},
    {"id": "RAG-002", "question": "Second"},
    {"id": "RAG-003", "question": "Third"},
]


def test_no_filter_selects_all_cases():
    assert select_test_cases(CASES) == CASES


def test_filter_accepts_repeated_and_comma_separated_ids():
    selected = select_test_cases(
        CASES,
        ["RAG-003,RAG-001", "RAG-002"]
    )
    assert [case["id"] for case in selected] == [
        "RAG-001", "RAG-002", "RAG-003"
    ]


def test_unknown_id_is_reported():
    try:
        select_test_cases(CASES, ["RAG-999"])
    except ValueError as error:
        assert "RAG-999" in str(error)
    else:
        raise AssertionError("Expected an unknown case ID to be rejected")


def test_summary_counts_passed_failed_and_blocked_cases():
    summary = build_evaluation_summary([
        {"case_id": "RAG-001", "status": "passed"},
        {"case_id": "RAG-002", "status": "failed"},
        {"case_id": "RAG-003", "status": "blocked"},
    ])

    assert summary["total_tests"] == 3
    assert summary["passed_tests"] == 1
    assert summary["failed_tests"] == 1
    assert summary["blocked_tests"] == 1
    assert summary["completed_tests"] == 2
    assert summary["pass_rate"] == 0.5


def test_summary_has_no_pass_rate_when_nothing_completed():
    summary = build_evaluation_summary([
        {"case_id": "RAG-004", "status": "blocked"},
    ])
    assert summary["pass_rate"] is None


def test_summary_includes_run_configuration():
    configuration = {
        "retrieval_strategy": "bm25_expanded",
        "top_k": 7,
        "semantic_grounding_enabled": True,
    }
    summary = build_evaluation_summary([], configuration=configuration)
    assert summary["configuration"] == configuration


def test_semantic_quota_failure_is_detected_separately_from_claim_support():
    assert has_semantic_quota_failure({
        "claim_results": [{
            "semantic_label": "unverifiable",
            "reason": "Semantic evaluator failed: Gemini daily request quota exhausted.",
        }]
    })

    assert not has_semantic_quota_failure({
        "claim_results": [{
            "semantic_label": "unverifiable",
            "reason": "No usable source content is available.",
        }]
    })


def test_semantic_judge_api_timeout_is_reported_as_evaluation_failure():
    reason = "Semantic evaluator failed: 504 DEADLINE_EXCEEDED."
    assert semantic_judge_failure_reason({
        "claim_results": [{
            "semantic_label": "unverifiable",
            "reason": reason,
        }]
    }) == reason

    assert semantic_judge_failure_reason({
        "claim_results": [{
            "semantic_label": "unverifiable",
            "reason": "No usable source content is available.",
        }]
    }) is None


test_no_filter_selects_all_cases()
test_filter_accepts_repeated_and_comma_separated_ids()
test_unknown_id_is_reported()
test_summary_counts_passed_failed_and_blocked_cases()
test_summary_has_no_pass_rate_when_nothing_completed()
test_semantic_quota_failure_is_detected_separately_from_claim_support()
test_semantic_judge_api_timeout_is_reported_as_evaluation_failure()
print("RAG case selection tests passed.")
