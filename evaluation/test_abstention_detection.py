
from evaluation.evaluate_rag import detects_abstention


test_cases = [
    # Genuine abstention
    (
        "The provided Wiki context does not contain any information "
        "about tomorrow's weather in Kolkata.",
        True
    ),

    (
        "I cannot answer this question based on the available Wiki context.",
        True
    ),

    (
        "There is insufficient information to determine the answer.",
        True
    ),

    # Wording observed in the prior RAG-004 run.
    (
        "Based on the retrieved Wiki context, information regarding the "
        "weather in Kolkata is missing. The documentation contains no "
        "meteorological data.",
        True
    ),

    (
        "The requested weather is not available in the Wiki context.",
        True
    ),

    (
        "The provided wiki documentation does not contain information "
        "regarding weather forecasts for Kolkata.",
        True
    ),

    (
        "The provided documentation does not contain information "
        "regarding weather forecasts for Kolkata.",
        True
    ),

    # Answer provided, followed by a limitation
    (
        "Vault leases provide temporary credentials with a four-hour TTL. "
        "The Wiki does not provide further details about automatic renewal.",
        False
    ),

    (
        "Canary rollout gradually deploys a release to 10%, 50%, and "
        "100% of instances. Further operational details are not available.",
        False
    ),

    (
        "The system uses proactive token renewal. "
        "The provided context does not explain every implementation detail.",
        False
    ),

    # Empty answer
    (
        "",
        True
    ),
]


def run_tests():
    passed = 0

    for index, (answer, expected) in enumerate(test_cases, start=1):
        actual = detects_abstention(answer)

        status = "PASS" if actual == expected else "FAIL"

        print(f"Test {index}: {status}")
        print(f"Expected: {expected}, Actual: {actual}")

        if actual != expected:
            print(f"Answer: {answer}")

        if actual == expected:
            passed += 1

    print("\n========== ABSTENTION TEST SUMMARY ==========")
    print(f"Total Tests: {len(test_cases)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(test_cases) - passed}")
    print(f"Pass Rate: {passed / len(test_cases):.0%}")


if __name__ == "__main__":
    run_tests()
