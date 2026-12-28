import json
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import evaluate_rag


def test_fact_coverage_requires_distinct_facts_and_verbatim_evidence():
    facts = ["Tokens are stored in Redis.", "Cookies are secure."]
    answer = "Tokens live in Redis."
    valid = [
        {"fact": facts[0], "covered": True, "evidence": "Tokens live in Redis."},
        {"fact": facts[1], "covered": False, "evidence": ""},
    ]
    with patch.object(
        evaluate_rag, "generate_content",
        return_value=SimpleNamespace(text=json.dumps({"facts": valid})),
    ):
        result = evaluate_rag.evaluate_fact_coverage("Where?", answer, facts)
    assert result["coverage"] == 0.5

    invalid_results = [
        [valid[0], valid[0]],
        [dict(valid[0], evidence="An invented quote."), valid[1]],
        [dict(valid[0], covered="true"), valid[1]],
        [valid[0]],
    ]
    for details in invalid_results:
        with patch.object(
            evaluate_rag, "generate_content",
            return_value=SimpleNamespace(text=json.dumps({"facts": details})),
        ):
            result = evaluate_rag.evaluate_fact_coverage("Where?", answer, facts)
        assert result["coverage"] is None
        assert "error" in result


if __name__ == "__main__":
    test_fact_coverage_requires_distinct_facts_and_verbatim_evidence()
    print("Fact coverage validation tests passed.")
