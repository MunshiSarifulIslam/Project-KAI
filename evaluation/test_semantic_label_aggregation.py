
from evaluation.citation_grounding import (
    evaluate_semantic_citation_grounding
)


# Deterministic mock: no Gemini API calls.
def mock_five_label_evaluator(claim, source_contents):

    test_results = {
        "claim_supported": {
            "label": "supported",
            "reason": "The source fully supports the claim.",
            "supporting_evidence": ["The token expires after 15 minutes."],
            "missing_information": [],
            "confidence": 0.99
        },
        "claim_partial": {
            "label": "partially_supported",
            "reason": "The source supports the main point but lacks a detail.",
            "supporting_evidence": ["The system refreshes the access token."],
            "missing_information": ["The exact refresh interval."],
            "confidence": 0.90
        },
        "claim_contradicted": {
            "label": "contradicted",
            "reason": "The source explicitly gives a different value.",
            "supporting_evidence": ["The timeout is 15 minutes."],
            "missing_information": [],
            "confidence": 0.98
        },
        "claim_unsupported": {
            "label": "unsupported",
            "reason": "The source contains no evidence for this claim.",
            "supporting_evidence": [],
            "missing_information": ["Evidence for the claimed behavior."],
            "confidence": 0.95
        }
    }

    for key, result in test_results.items():
        if key in claim:
            return result

    return {
        "label": "unverifiable",
        "reason": "No usable source content is available.",
        "supporting_evidence": [],
        "missing_information": ["Usable source content."],
        "confidence": 1.0
    }


mapped_claims = [
    {
        "claim": "claim_supported",
        "source_ids": ["S1"],
        "sources": [
            {"id": "S1", "exists": True, "content": "Token expires after 15 minutes."}
        ]
    },
    {
        "claim": "claim_partial",
        "source_ids": ["S2"],
        "sources": [
            {"id": "S2", "exists": True, "content": "The system refreshes access tokens."}
        ]
    },
    {
        "claim": "claim_contradicted",
        "source_ids": ["S3"],
        "sources": [
            {"id": "S3", "exists": True, "content": "The timeout is 15 minutes."}
        ]
    },
    {
        "claim": "claim_unsupported",
        "source_ids": ["S4"],
        "sources": [
            {"id": "S4", "exists": True, "content": "The system uses token authentication."}
        ]
    },
    {
        "claim": "claim_unverifiable",
        "source_ids": ["S99"],
        "sources": [
            {"id": "S99", "exists": False, "content": None}
        ]
    }
]


result = evaluate_semantic_citation_grounding(
    mapped_claims,
    mock_five_label_evaluator
)


# Five-label aggregation assertions.
expected_labels = {
    "supported": 1,
    "partially_supported": 1,
    "contradicted": 1,
    "unsupported": 1,
    "unverifiable": 1
}

assert result["semantic_label_counts"] == expected_labels

# Legacy compatibility assertions.
assert result["total_claims"] == 5
assert result["supported_claims"] == 1
assert result["insufficient_evidence_claims"] == 3
assert result["unverifiable_claims"] == 1
assert result["semantic_grounding_score"] == 20.0

# Additional output assertions.
assert result["partially_supported_claims"] == 1
assert result["contradicted_claims"] == 1
assert result["unsupported_claims"] == 1
assert result["semantic_verification"] is True

print("All five-label semantic aggregation tests passed.")
print("\nSemantic Label Aggregation")
print("--------------------------")

for label, count in result["semantic_label_counts"].items():
    print(f"{label}: {count}")

print(f"\nTotal claims: {result['total_claims']}")
print(f"Legacy supported: {result['supported_claims']}")
print(f"Legacy insufficient evidence: {result['insufficient_evidence_claims']}")
print(f"Legacy unverifiable: {result['unverifiable_claims']}")
print(f"Semantic grounding score: {result['semantic_grounding_score']}%")
