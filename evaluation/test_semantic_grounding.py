
from evaluation.citation_grounding import (
    evaluate_semantic_citation_grounding
)


# Local mock: deterministic test responses.
# This does NOT perform real semantic understanding.

def mock_semantic_evaluator(claim, source_contents):

    if "two minutes before expiration" in claim:
        return {
            "status": "supported",
            "reason": "The source specifies a refresh threshold of 120 seconds.",
            "confidence": 0.99
        }

    if "every hour" in claim:
        return {
            "status": "insufficient_evidence",
            "reason": "The source does not support an hourly refresh interval.",
            "confidence": 0.98
        }

    return {
        "status": "supported",
        "reason": "The mock evaluator marked this claim as supported.",
        "confidence": 0.95
    }



mapped_claims = [
    {
        "claim": "The BFF refreshes the token two minutes before expiration.",
        "source_ids": ["S1"],
        "sources": [
            {
                "source_id": "S1",
                "exists": True,
                "content": (
                    "The BFF initiates token refresh when "
                    "the access token TTL falls below 120 seconds."
                )
            }
        ]
    },
    {
        "claim": "The BFF refreshes the token every hour.",
        "source_ids": ["S2"],
        "sources": [
            {
                "source_id": "S2",
                "exists": True,
                "content": (
                    "The BFF initiates token refresh when "
                    "the access token TTL falls below 120 seconds."
                )
            }
        ]
    },
    {
        "claim": "The token is stored securely.",
        "source_ids": ["S99"],
        "sources": [
            {
                "source_id": "S99",
                "exists": False,
                "content": None
            }
        ]
    }
]


result = evaluate_semantic_citation_grounding(
    mapped_claims=mapped_claims,
    semantic_evaluator=mock_semantic_evaluator
)

assert result["total_claims"] == 3
assert result["supported_claims"] == 1
assert result["insufficient_evidence_claims"] == 1
assert result["unverifiable_claims"] == 1
assert result["semantic_grounding_score"] == 33.33
assert result["score_type"] == "semantic_judgement"
assert result["semantic_verification"] is True

print("All semantic grounding tests passed.")

print("\nSemantic Grounding Report")
print("-------------------------")
print("Total claims:", result["total_claims"])
print("Supported:", result["supported_claims"])
print("Insufficient evidence:", result["insufficient_evidence_claims"])
print("Unverifiable:", result["unverifiable_claims"])
print("Semantic grounding score:", result["semantic_grounding_score"], "%")

for item in result["claim_results"]:
    print("\nClaim:", item["claim"])
    print("Status:", item["status"])
    print("Reason:", item["reason"])
    print("Confidence:", item["confidence"])
