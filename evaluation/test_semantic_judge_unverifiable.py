
from unittest.mock import patch

from evaluation import semantic_judge


def run_tests():

    case_id = "SG-010"

    claim = (
        "The application uses biometric facial recognition "
        "to authenticate users."
    )

    source_contents = []

    # Ensure the Gemini API is never called.
    with patch.object(
        semantic_judge.client.models,
        "generate_content",
        side_effect=AssertionError(
            "Gemini API should not be called for empty evidence."
        )
    ):

        result = semantic_judge.judge_claim(
            case_id=case_id,
            claim=claim,
            source_contents=source_contents
        )

    # Validate the deterministic result.
    assert result["case_id"] == case_id
    assert result["label"] == "unverifiable"
    assert result["supporting_evidence"] == []
    assert result["reason"]
    assert result["missing_information"]
    assert result["confidence"] == 1.0

    print("All unverifiable judge tests passed.")
    print("\nTest Result:")
    print(result)


if __name__ == "__main__":
    run_tests()
