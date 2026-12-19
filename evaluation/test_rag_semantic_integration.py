
from evaluation.citation_grounding import (
    extract_cited_claims,
    map_claims_to_sources,
    evaluate_semantic_citation_grounding
)


def mock_semantic_evaluator(claim, source_contents):
    """
    Deterministic mock judge.
    No Gemini API calls.
    """

    if "15 minutes" in claim:
        return {
            "case_id": "TEST-001",
            "label": "supported",
            "reason": "The source explicitly confirms the token expiry.",
            "supporting_evidence": [
                "The access token expires after 15 minutes."
            ],
            "missing_information": [],
            "confidence": 0.99
        }

    if "every hour" in claim:
        return {
            "case_id": "TEST-001",
            "label": "contradicted",
            "reason": "The source specifies a different refresh interval.",
            "supporting_evidence": [
                "The refresh threshold is 120 seconds."
            ],
            "missing_information": [
                "No hourly refresh interval is documented."
            ],
            "confidence": 0.98
        }

    return {
        "case_id": "TEST-001",
        "label": "unverifiable",
        "reason": "The available source does not contain usable evidence.",
        "supporting_evidence": [],
        "missing_information": [
            "Evidence for this claim is unavailable."
        ],
        "confidence": 0.95
    }


def run_test():

    # --------------------------------------------------------
    # 1. Simulated RAG answer
    # --------------------------------------------------------

    answer = """
    The access token expires after 15 minutes. [S1]

    The BFF refreshes the token every hour. [S2]

    The application stores user preferences securely. [S3]
    """

    # --------------------------------------------------------
    # 2. Simulated retrieved sources
    # --------------------------------------------------------

    sources = [
        {
            "source_id": "S1",
            "content": "The access token expires after 15 minutes."
        },
        {
            "source_id": "S2",
            "content": "The BFF refreshes the token 120 seconds before expiry."
        },
        {
            "source_id": "S3",
            "content": ""
        }
    ]

    # --------------------------------------------------------
    # 3. Extract cited claims
    # --------------------------------------------------------

    claims = extract_cited_claims(answer)

    assert len(claims) == 3, (
        f"Expected 3 claims, got {len(claims)}"
    )

    # --------------------------------------------------------
    # 4. Map claims to retrieved sources
    # --------------------------------------------------------

    mapped_claims = map_claims_to_sources(
        claims,
        sources
    )

    assert len(mapped_claims) == 3

    # --------------------------------------------------------
    # 5. Evaluate semantic citation grounding
    # --------------------------------------------------------

    results = evaluate_semantic_citation_grounding(
        mapped_claims,
        mock_semantic_evaluator
    )

    # --------------------------------------------------------
    # 6. Validate integration results
    # --------------------------------------------------------

    assert results["total_claims"] == 3

    labels = results["semantic_label_counts"]

    assert labels["supported"] == 1
    assert labels["contradicted"] == 1
    assert labels["unverifiable"] == 1

    assert results["score_type"] == "semantic_judgement"

    # --------------------------------------------------------
    # 7. Display report
    # --------------------------------------------------------

    print("RAG Semantic Grounding Integration Test Passed!")

    print("\nSemantic Grounding Integration Report")
    print("-------------------------------------")

    print("Total Claims:", results["total_claims"])

    print("\nSemantic Labels:")

    for label, count in labels.items():
        print(f"  {label}: {count}")

    print(
        "\nSemantic Grounding Score:",
        f"{results['semantic_grounding_score']}%"
    )

    print("\nIndividual Claims:")

    for item in results["claim_results"]:
        print("\nClaim:", item["claim"])
        print("Label:", item["semantic_label"])
        print("Status:", item["status"])
        print("Reason:", item["reason"])

    print("\nAll integration assertions passed!")


if __name__ == "__main__":
    run_test()
