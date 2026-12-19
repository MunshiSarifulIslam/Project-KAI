
from evaluation.semantic_judge import judge_claim


def run_live_test():

    case_id = "SG-013"

    claim = (
        "The API gateway limits each user to "
        "100 requests per minute."
    )

    source_contents = [
        (
            "The BFF gateway automatically initiates token "
            "refresh when the access token TTL falls "
            "below 120 seconds."
        )
    ]

    expected_label = "unsupported"

    print("\n========== GEMINI SEMANTIC JUDGE ==========\n")
    print("Case ID:", case_id)
    print("Claim:", claim)
    print("Expected Label:", expected_label)
    print("\nCalling Gemini once...\n")

    result = judge_claim(
        case_id=case_id,
        claim=claim,
        source_contents=source_contents
    )

    print("\nSemantic Judge Result:")
    print(result)

    print("\n========== VALIDATION ==========")
    print("Expected Label:", expected_label)
    print("Predicted Label:", result["label"])
    print("Reason:", result["reason"])
    print("Supporting Evidence:", result["supporting_evidence"])
    print("Missing Information:", result["missing_information"])
    print("Confidence:", result["confidence"])

    if result["label"] == expected_label:
        print("\nRESULT: PASS")
    else:
        print("\nRESULT: FAIL")

    print("\n================================\n")


if __name__ == "__main__":
    run_live_test()
