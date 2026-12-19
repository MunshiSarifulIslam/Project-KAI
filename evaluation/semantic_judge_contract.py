
VALID_JUDGE_LABELS = {
    "supported",
    "partially_supported",
    "contradicted",
    "unsupported",
    "unverifiable"
}


REQUIRED_FIELDS = {
    "case_id",
    "label",
    "reason",
    "supporting_evidence",
    "missing_information",
    "confidence"
}


def validate_judge_response(response, expected_case_id=None):
    """
    Validate the structured output returned by a semantic judge.

    This function validates structure only.
    It does not determine whether a claim is factually supported.
    """

    if not isinstance(response, dict):
        raise ValueError("Judge response must be a dictionary.")

    missing_fields = REQUIRED_FIELDS - set(response.keys())

    if missing_fields:
        raise ValueError(
            f"Missing required fields: {sorted(missing_fields)}"
        )

    case_id = response["case_id"]
    label = response["label"]
    reason = response["reason"]
    supporting_evidence = response["supporting_evidence"]
    missing_information = response["missing_information"]
    confidence = response["confidence"]

    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id must be a non-empty string.")

    if expected_case_id and case_id != expected_case_id:
        raise ValueError(
            f"Case ID mismatch: expected {expected_case_id}, got {case_id}"
        )

    if label not in VALID_JUDGE_LABELS:
        raise ValueError(f"Invalid semantic label: {label}")

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty string.")

    if not isinstance(supporting_evidence, list):
        raise ValueError("supporting_evidence must be a list.")

    if not all(
        isinstance(item, str) and item.strip()
        for item in supporting_evidence
    ):
        raise ValueError(
            "Every supporting evidence item must be a non-empty string."
        )

    if not isinstance(missing_information, list):
        raise ValueError("missing_information must be a list.")

    if not all(
        isinstance(item, str) and item.strip()
        for item in missing_information
    ):
        raise ValueError(
            "Every missing information item must be a non-empty string."
        )

    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
    ):
        raise ValueError("confidence must be a number between 0 and 1.")

    # A missing source cannot establish support or contradiction.
    if label == "unverifiable" and supporting_evidence:
        raise ValueError(
            "Unverifiable responses must not contain supporting evidence."
        )

    return {
        "case_id": case_id,
        "label": label,
        "reason": reason.strip(),
        "supporting_evidence": supporting_evidence,
        "missing_information": missing_information,
        "confidence": float(confidence)
    }
