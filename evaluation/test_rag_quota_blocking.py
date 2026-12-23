import json
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from evaluation import evaluate_rag


def test_semantic_quota_failure_is_reported_as_blocked():
    test_case = {
        "id": "RAG-TEST-QUOTA",
        "question": "Where is the token stored?",
        "should_be_answerable": True,
        "expected_facts": [],
    }
    generated = {
        "answer": "The token is stored in Redis [S1].",
        "sources": [{"source_id": "S1", "content": "Stored in Redis."}],
    }
    grounding = {
        "total_claims": 1,
        "semantic_grounding_score": None,
        "semantic_label_counts": {"unverifiable": 1},
        "claim_results": [{
            "claim": "The token is stored in Redis.",
            "semantic_label": "unverifiable",
            "status": "unverifiable",
            "reason": "Semantic evaluator failed: Gemini daily request quota exhausted.",
        }],
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        report_path = Path(temp_dir) / "report.json"
        output = StringIO()

        with (
            patch.object(evaluate_rag, "generate_answer", return_value=generated),
            patch.object(
                evaluate_rag,
                "evaluate_semantic_citation_grounding",
                return_value=grounding,
            ),
            redirect_stdout(output),
        ):
            summary = evaluate_rag.run_evaluation(
                [test_case],
                report_path=report_path,
            )

        saved_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert summary["blocked_tests"] == 1
    assert summary["failed_tests"] == 0
    assert summary["results"][0]["status"] == "blocked"
    assert saved_report["results"][0]["status"] == "blocked"
    assert "RESULT: BLOCKED" in output.getvalue()


def test_semantic_judge_timeout_is_reported_as_blocked():
    test_case = {
        "id": "RAG-TEST-TIMEOUT",
        "question": "Where is the token stored?",
        "should_be_answerable": True,
        "expected_facts": [],
    }
    generated = {
        "answer": "The token is stored in Redis [S1].",
        "sources": [{"source_id": "S1", "content": "Stored in Redis."}],
    }
    grounding = {
        "total_claims": 1,
        "semantic_grounding_score": None,
        "semantic_label_counts": {"unverifiable": 1},
        "claim_results": [{
            "claim": "The token is stored in Redis.",
            "semantic_label": "unverifiable",
            "status": "unverifiable",
            "reason": "Semantic evaluator failed: 504 DEADLINE_EXCEEDED.",
        }],
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        report_path = Path(temp_dir) / "report.json"
        output = StringIO()

        with (
            patch.object(evaluate_rag, "generate_answer", return_value=generated),
            patch.object(
                evaluate_rag,
                "evaluate_semantic_citation_grounding",
                return_value=grounding,
            ),
            redirect_stdout(output),
        ):
            summary = evaluate_rag.run_evaluation(
                [test_case],
                report_path=report_path,
            )

        saved_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert summary["blocked_tests"] == 1
    assert summary["failed_tests"] == 0
    assert summary["results"][0]["status"] == "blocked"
    assert saved_report["results"][0]["status"] == "blocked"
    assert "RESULT: BLOCKED" in output.getvalue()


test_semantic_quota_failure_is_reported_as_blocked()
test_semantic_judge_timeout_is_reported_as_blocked()
print("RAG quota blocking tests passed.")
