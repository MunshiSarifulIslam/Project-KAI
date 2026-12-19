
from evaluation.semantic_judge_contract import (
    validate_judge_response
)


VALID_RESPONSE = {
    "case_id": "SG-001",
    "label": "supported",
    "reason": "The source states a refresh threshold of 120 seconds.",
    "supporting_evidence": [
        "The BFF initiates token refresh when the access token TTL falls below 120 seconds."
    ],
    "missing_information": [],
    "confidence": 0.99
}


def expect_validation_error(response, expected_case_id=None):

    try:
        validate_judge_response(
            response,
            expected_case_id=expected_case_id
        )

    except ValueError:
        return True

    return False


def run_tests():

    # 1. Valid response.
    validated = validate_judge_response(
        VALID_RESPONSE,
        expected_case_id="SG-001"
    )

    assert validated["label"] == "supported"
    print("PASS | Valid judge response")

    # 2. All five labels must be accepted.
    for label in [
        "supported",
        "partially_supported",
        "contradicted",
        "unsupported",
        "unverifiable"
    ]:
        response = dict(VALID_RESPONSE)
        response["label"] = label

        if label == "unverifiable":
            response["supporting_evidence"] = []

        validate_judge_response(response)

    print("PASS | All five semantic labels")

    # 3. Missing field.
    response = dict(VALID_RESPONSE)
    del response["confidence"]

    assert expect_validation_error(response)
    print("PASS | Missing field rejection")

    # 4. Invalid label.
    response = dict(VALID_RESPONSE)
    response["label"] = "maybe_supported"

    assert expect_validation_error(response)
    print("PASS | Invalid label rejection")

    # 5. Invalid confidence.
    response = dict(VALID_RESPONSE)
    response["confidence"] = 1.5

    assert expect_validation_error(response)
    print("PASS | Invalid confidence rejection")

    # 6. Case ID mismatch.
    assert expect_validation_error(
        VALID_RESPONSE,
        expected_case_id="SG-999"
    )
    print("PASS | Case ID mismatch rejection")

    # 7. Unverifiable response with evidence.
    response = dict(VALID_RESPONSE)
    response["label"] = "unverifiable"

    assert expect_validation_error(response)
    print("PASS | Unverifiable evidence rejection")

    print("\nAll semantic judge contract tests passed.")


if __name__ == "__main__":
    run_tests()
