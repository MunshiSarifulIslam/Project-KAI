
from evaluation.citation_grounding import (
    extract_cited_claims,
    map_claims_to_sources,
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

def test_extract_cited_claims_ignores_structural_labels():

    answer = """
    The access token expires after 15 minutes. [S1]
    *(Source: )* [S1]
    Source: [S2]
    The refresh token is stored securely. [S3]
    """

    claims = extract_cited_claims(answer)

    assert len(claims) == 2

    assert claims[0]["claim"] == (
        "The access token expires after 15 minutes."
    )

    assert claims[1]["claim"] == (
        "The refresh token is stored securely."
    )


def test_extract_cited_claims_preserves_nested_bullet_context():

    answer = """
    * **Sev-1** (Complete outage of a Tier-1 service) [S1]
      * Acknowledge SLA: 5 minutes [S1]
      * Postmortem due: within 48 hours [S1]
    * **Sev-2** (Major feature degradation) [S2]
      * Acknowledge SLA: 15 minutes [S2]
    """

    claims = extract_cited_claims(answer)

    assert claims[1]["claim"] == (
        "**Sev-1** (Complete outage of a Tier-1 service) — "
        "Acknowledge SLA: 5 minutes"
    )
    assert claims[1]["source_ids"] == ["S1"]

    assert claims[2]["claim"] == (
        "**Sev-1** (Complete outage of a Tier-1 service) — "
        "Postmortem due: within 48 hours"
    )

    assert claims[4]["claim"] == (
        "**Sev-2** (Major feature degradation) — "
        "Acknowledge SLA: 15 minutes"
    )
    assert claims[4]["source_ids"] == ["S2"]


def test_extract_cited_claims_keeps_heading_context_and_skips_missing_info():

    answer = """
    ## Severity response policy
    ### Sev-1
    * Acknowledge SLA: 5 minutes [S1]
    * Status update cadence: every 30 minutes [S1]

    ### 2. Missing Information
    * The wiki does not specify weekend staffing [S1].
    """

    claims = extract_cited_claims(answer)

    assert len(claims) == 2
    assert claims[0]["claim"] == (
        "Severity response policy — Sev-1 — Acknowledge SLA: 5 minutes"
    )
    assert claims[1]["claim"] == (
        "Severity response policy — Sev-1 — "
        "Status update cadence: every 30 minutes"
    )


def test_extract_cited_claims_skips_bold_meta_labels_and_list_leads():

    answer = """
    RFCs and ADRs are mandatory for the following architecture or
    engineering changes: [S1]
    * Introducing a new datastore requires an RFC. [S1]

    **Missing Information:**
    * The Wiki does not specify a local team's review schedule. [S1]
    """

    claims = extract_cited_claims(answer)

    assert len(claims) == 1
    assert claims[0]["claim"] == (
        "Introducing a new datastore requires an RFC."
    )


def test_extract_cited_claims_resolves_list_pronouns():

    answer = """
    * Standard changes are routine stateless application releases. [S1]
    * These changes are automatically logged with a CHG record. [S1]
    """

    claims = extract_cited_claims(answer)

    assert len(claims) == 2
    assert claims[1]["claim"] == (
        "Standard changes are routine stateless application releases. — "
        "These changes are automatically logged with a CHG record."
    )
    assert claims[1]["source_ids"] == ["S1"]

    answer = """
    * Standard changes are routine stateless application releases. [S1]
    * These changes are automatically logged with a CHG record. [S1]
    * They pass Vanguard CI gates before release. [S1]
    """
    claims = extract_cited_claims(answer)

    assert claims[2]["claim"] == (
        "Standard changes are routine stateless application releases. — "
        "These changes are automatically logged with a CHG record. — "
        "They pass Vanguard CI gates before release."
    )
    assert claims[2]["source_ids"] == ["S1"]


def test_extract_cited_claims_preserves_inline_bold_bullet_scope():
    answer = """\
### Production Change Classifications
* **Standard Change (Pre-approved):** These releases are routine and are automatically logged with a CHG record [S1].
* **Normal Change (Peer + Lead approval):** These changes require peer and service-owner approval 24 hours ahead [S1].
"""

    claims = extract_cited_claims(answer)

    assert len(claims) == 2
    assert "Standard Change (Pre-approved)" in claims[0]["claim"]
    assert "Normal Change (Peer + Lead approval)" in claims[1]["claim"]
    assert "These changes require peer" in claims[1]["claim"]


def test_extract_cited_claims_supports_grouped_source_ids():

    answer = (
        "The BFF encrypts the token bundle and stores it in Redis "
        "[S3, S4]."
    )

    claims = extract_cited_claims(answer)

    assert len(claims) == 1
    assert claims[0]["claim"] == (
        "The BFF encrypts the token bundle and stores it in Redis ."
    )
    assert claims[0]["source_ids"] == ["S3", "S4"]


def test_grouped_citation_does_not_merge_the_next_sentence():
    claims = extract_cited_claims(
        "The BFF encrypts tokens. [S3, S4] "
        "The browser receives a cookie. [S2]"
    )

    assert [claim["claim"] for claim in claims] == [
        "The BFF encrypts tokens.",
        "The browser receives a cookie.",
    ]
    assert [claim["source_ids"] for claim in claims] == [
        ["S3", "S4"],
        ["S2"],
    ]


def test_semantic_judge_receives_source_metadata():

    mapped_claims = map_claims_to_sources(
        claims=[{
            "claim": (
                "The Production Change Management & Incident Policy "
                "defines severity response SLAs."
            ),
            "source_ids": ["S1"]
        }],
        sources=[{
            "source_id": "S1",
            "document_title": "Production Change Management & Incident Policy",
            "section_heading": "Incident Severity SLAs",
            "content": "| Sev-1 | Acknowledge SLA: 5 minutes |"
        }]
    )

    def metadata_evaluator(claim, source_contents):
        assert "Document title: Production Change Management & Incident Policy" in source_contents[0]
        assert "Section: Incident Severity SLAs" in source_contents[0]
        return {
            "label": "supported",
            "reason": "The metadata and evidence support the claim.",
            "supporting_evidence": [
                "Document title: Production Change Management & Incident Policy"
            ],
            "missing_information": [],
            "confidence": 0.99
        }

    result = evaluate_semantic_citation_grounding(
        mapped_claims,
        metadata_evaluator
    )

    assert result["semantic_label_counts"]["supported"] == 1


test_extract_cited_claims_ignores_structural_labels()
test_extract_cited_claims_preserves_nested_bullet_context()
test_extract_cited_claims_keeps_heading_context_and_skips_missing_info()
test_extract_cited_claims_skips_bold_meta_labels_and_list_leads()
test_extract_cited_claims_resolves_list_pronouns()
test_extract_cited_claims_preserves_inline_bold_bullet_scope()
test_extract_cited_claims_supports_grouped_source_ids()
test_grouped_citation_does_not_merge_the_next_sentence()
test_semantic_judge_receives_source_metadata()

print("Citation extraction regression test passed.")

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
