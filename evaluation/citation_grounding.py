
import re


# =========================================================
# 1. CITATION PATTERN
# =========================================================

CITATION_PATTERN = re.compile(r"\[S(\d+)\]")


# =========================================================
# 2. EXTRACT CLAIMS WITH CITATIONS
# =========================================================
   
def extract_cited_claims(answer: str) -> list[dict]:
    """
    Extracts sentence-level claims containing citations.

    Supports Markdown headings, bullets, numbered lists,
    multiple sentences per line, multiple citations, and
    decimal numbers.

    Decimal points between digits are not sentence boundaries.
    """

    if not answer or not answer.strip():
        return []

    claims = []

    for line in answer.splitlines():

        line = line.strip()

        if not line:
            continue

        # Remove Markdown formatting prefixes.
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+[.)]\s+", "", line)

        segments = []
        start = 0
        i = 0

        while i < len(line):

            char = line[i]

            if char in ".!?":

                # Ignore decimal points between digits.
                if (
                    char == "."
                    and i > 0
                    and i + 1 < len(line)
                    and line[i - 1].isdigit()
                    and line[i + 1].isdigit()
                ):
                    i += 1
                    continue

                # Include citations immediately following punctuation.
                end = i + 1

                while True:
                    citation_match = re.match(
                        r"\s*\[S\d+\]",
                        line[end:]
                    )

                    if not citation_match:
                        break

                    end += citation_match.end()

                # A sentence boundary requires whitespace followed
                # by the beginning of another sentence.
                if (
                    end < len(line)
                    and line[end].isspace()
                ):
                    next_position = end

                    while (
                        next_position < len(line)
                        and line[next_position].isspace()
                    ):
                        next_position += 1

                    if (
                        next_position < len(line)
                        and line[next_position].isupper()
                    ):
                        segments.append(line[start:end].strip())
                        start = next_position
                        i = next_position
                        continue

            i += 1

        # Preserve the remaining text.
        remaining = line[start:].strip()

        if remaining:
            segments.append(remaining)

        for segment in segments:

            citations = CITATION_PATTERN.findall(segment)

            if not citations:
                continue

            claim_text = CITATION_PATTERN.sub(
                "",
                segment
            ).strip()

            if not claim_text:
                continue

            # Ignore structural citation labels, not factual claims.
            normalized_claim = re.sub(
                r"[*_`~]",
                "",
                claim_text
            ).strip()

            if re.fullmatch(
                r"(?:source|sources|citation|citations)\s*:?",
                normalized_claim,
                flags=re.IGNORECASE
            ):
                continue


            claims.append({
                "claim": claim_text,
                "source_ids": list(dict.fromkeys(
                    f"S{number}" for number in citations
                ))
            })

    return claims



# =========================================================
# 3. MAP CLAIMS TO SOURCES
# =========================================================

def map_claims_to_sources(
    claims: list[dict],
    sources: list[dict]
) -> list[dict]:
    """
    Maps each cited claim to its corresponding Wiki sources.
    """

    source_lookup = {
        source.get("source_id"): source
        for source in sources
    }

    mapped_claims = []

    for claim_data in claims:

        mapped_sources = []

        for source_id in claim_data["source_ids"]:

            source = source_lookup.get(source_id)

            if source is None:
                mapped_sources.append({
                    "source_id": source_id,
                    "exists": False,
                    "content": None
                })

            else:
                mapped_sources.append({
                    "source_id": source_id,
                    "exists": True,
                    "content": source.get("content", "")
                })

        mapped_claims.append({
            "claim": claim_data["claim"],
            "source_ids": claim_data["source_ids"],
            "sources": mapped_sources
        })

    return mapped_claims


# =========================================================
# 4. VALIDATE CITATION SOURCE AVAILABILITY
# =========================================================

def evaluate_source_availability(
    mapped_claims: list[dict]
) -> dict:
    """
    Checks whether cited sources exist and contain Wiki content.

    This does not verify semantic claim-source support.
    """

    total_citations = 0
    valid_citations = 0
    invalid_citations = []

    for claim in mapped_claims:

        for source in claim["sources"]:

            total_citations += 1

            if not source["exists"]:
                invalid_citations.append({
                    "claim": claim["claim"],
                    "source_id": source["source_id"],
                    "reason": "Source ID does not exist."
                })

            elif not source["content"] or not source["content"].strip():
                invalid_citations.append({
                    "claim": claim["claim"],
                    "source_id": source["source_id"],
                    "reason": "Source content is empty."
                })

            else:
                valid_citations += 1

    return {
        "total_citations": total_citations,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "passed": len(invalid_citations) == 0
    }


# =========================================================
# 5. DETERMINISTIC CLAIM-SOURCE SUPPORT CHECK
# =========================================================

def evaluate_claim_source_support(
    claim: str,
    source_contents: list[str]
) -> dict:
    """
    Performs a basic deterministic claim-source comparison.

    This is a baseline heuristic, not a semantic entailment model.

    It identifies:
    - Exact or near-exact textual support.
    - Missing evidence.
    - Cases that need deeper semantic evaluation.
    """

    if not claim or not claim.strip():
        return {
            "status": "unverifiable",
            "reason": "Claim is empty."
        }

    valid_contents = [
        content.strip()
        for content in source_contents
        if content and content.strip()
    ]

    if not valid_contents:
        return {
            "status": "unverifiable",
            "reason": "No usable source content is available."
        }

    normalized_claim = " ".join(
        claim.lower().split()
    ).rstrip(".!?")

    normalized_sources = [
        " ".join(content.lower().split())
        for content in valid_contents
    ]

    for source_content in normalized_sources:

        if normalized_claim in source_content:
            return {
                "status": "supported",
                "reason": "Claim text appears in the cited source."
            }

    return {
        "status": "insufficient_evidence",
        "reason": (
            "Exact textual support was not found. "
            "Semantic verification is still required."
        )
    }


# =========================================================
# 6. COMPLETE CITATION GROUNDING EVALUATION
# =========================================================

def evaluate_citation_grounding(
    mapped_claims: list[dict]
) -> dict:
    """
    Evaluates all extracted claims against their cited sources.

    Reports:
    - Supported claims
    - Insufficient-evidence claims
    - Unverifiable claims
    - Exact-text grounding percentage
    - Individual claim results

    The grounding score is an exact-text matching metric,
    not a semantic accuracy score.
    """

    claim_results = []

    for claim_data in mapped_claims:

        source_contents = [
            source.get("content", "")
            for source in claim_data["sources"]
            if source.get("exists")
        ]

        support_result = evaluate_claim_source_support(
            claim=claim_data["claim"],
            source_contents=source_contents
        )

        claim_results.append({
            "claim": claim_data["claim"],
            "source_ids": claim_data["source_ids"],
            "status": support_result["status"],
            "reason": support_result["reason"]
        })

    total_claims = len(claim_results)

    supported_claims = sum(
        item["status"] == "supported"
        for item in claim_results
    )

    insufficient_evidence_claims = sum(
        item["status"] == "insufficient_evidence"
        for item in claim_results
    )

    unverifiable_claims = sum(
        item["status"] == "unverifiable"
        for item in claim_results
    )

    grounding_score = (
        round((supported_claims / total_claims) * 100, 2)
        if total_claims > 0
        else None
    )

    return {
        "total_claims": total_claims,
        "supported_claims": supported_claims,
        "insufficient_evidence_claims": insufficient_evidence_claims,
        "unverifiable_claims": unverifiable_claims,
        "grounding_score": grounding_score,
        "score_type": "exact_text_matching",
        "semantic_verification": False,
        "claim_results": claim_results
    }


# =========================================================
# 7. SEMANTIC CLAIM-SOURCE SUPPORT EVALUATION
# =========================================================

def evaluate_semantic_claim_support(
    claim: str,
    source_contents: list[str],
    semantic_evaluator
) -> dict:
    """
    Evaluates semantic claim-source support.

    Supports both:
    - Legacy three-status evaluators.
    - The new five-label semantic judge.

    The original five-label result is preserved.
    """

    if not claim or not claim.strip():
        return {
            "status": "unverifiable",
            "semantic_label": "unverifiable",
            "reason": "Claim is empty."
        }

    valid_contents = [
        content.strip()
        for content in source_contents
        if isinstance(content, str) and content.strip()
    ]

    if not valid_contents:
        return {
            "status": "unverifiable",
            "semantic_label": "unverifiable",
            "reason": "No usable source content is available."
        }

    if not callable(semantic_evaluator):
        return {
            "status": "unverifiable",
            "semantic_label": "unverifiable",
            "reason": "A valid semantic evaluator was not provided."
        }

    try:
        result = semantic_evaluator(
            claim=claim,
            source_contents=valid_contents
        )

    except Exception as error:
        return {
            "status": "unverifiable",
            "semantic_label": "unverifiable",
            "reason": f"Semantic evaluator failed: {error}"
        }

    if not isinstance(result, dict):
        return {
            "status": "unverifiable",
            "semantic_label": "unverifiable",
            "reason": "Semantic evaluator returned an invalid result."
        }

    # New five-label semantic judge.
    semantic_label = result.get("label")

    allowed_labels = {
        "supported",
        "partially_supported",
        "contradicted",
        "unsupported",
        "unverifiable"
    }

    if semantic_label is not None:

        if semantic_label not in allowed_labels:
            return {
                "status": "unverifiable",
                "semantic_label": "unverifiable",
                "reason": "Semantic evaluator returned an unknown label."
            }

        # Preserve compatibility with the legacy three-status interface.
        legacy_status = (
            "supported"
            if semantic_label == "supported"
            else "unverifiable"
            if semantic_label == "unverifiable"
            else "insufficient_evidence"
        )

        return {
            "status": legacy_status,
            "semantic_label": semantic_label,
            "reason": result.get("reason", "No explanation provided."),
            "supporting_evidence": result.get("supporting_evidence", []),
            "missing_information": result.get("missing_information", []),
            "confidence": result.get("confidence")
        }

    # Legacy evaluator compatibility.
    legacy_status = result.get("status")

    allowed_statuses = {
        "supported",
        "insufficient_evidence",
        "unverifiable"
    }

    if legacy_status not in allowed_statuses:
        return {
            "status": "unverifiable",
            "semantic_label": None,
            "reason": "Semantic evaluator returned an unknown status."
        }

    return {
        "status": legacy_status,
        "semantic_label": None,
        "reason": result.get("reason", "No explanation provided."),
        "confidence": result.get("confidence")
    }



# =========================================================
# 8. COMPLETE SEMANTIC GROUNDING EVALUATION
# =========================================================

def evaluate_semantic_citation_grounding(
    mapped_claims: list[dict],
    semantic_evaluator
) -> dict:
    """
    Evaluates every extracted claim using an injected semantic evaluator.

    Maintains backward compatibility with the legacy three-status interface
    while separately aggregating the five semantic labels.
    """

    claim_results = []

    valid_semantic_labels = {
        "supported",
        "partially_supported",
        "contradicted",
        "unsupported",
        "unverifiable"
    }

    for claim_data in mapped_claims:

        source_contents = [
            source.get("content", "")
            for source in claim_data["sources"]
            if source.get("exists")
        ]

        support_result = evaluate_semantic_claim_support(
            claim=claim_data["claim"],
            source_contents=source_contents,
            semantic_evaluator=semantic_evaluator
        )

        semantic_label = support_result.get("semantic_label")

        if semantic_label not in valid_semantic_labels:
            semantic_label = None

        claim_results.append({
            "claim": claim_data["claim"],
            "source_ids": claim_data["source_ids"],
            "status": support_result["status"],
            "semantic_label": semantic_label,
            "reason": support_result["reason"],
            "supporting_evidence": support_result.get(
                "supporting_evidence", []
            ),
            "missing_information": support_result.get(
                "missing_information", []
            ),
            "confidence": support_result.get("confidence")
        })

    total_claims = len(claim_results)

    # Legacy three-status aggregation (preserved).
    supported_claims = sum(
        item["status"] == "supported"
        for item in claim_results
    )

    insufficient_evidence_claims = sum(
        item["status"] == "insufficient_evidence"
        for item in claim_results
    )

    unverifiable_claims = sum(
        item["status"] == "unverifiable"
        for item in claim_results
    )

    # New five-label semantic aggregation.
    semantic_label_counts = {
        label: sum(
            item["semantic_label"] == label
            for item in claim_results
        )
        for label in valid_semantic_labels
    }

    semantic_grounding_score = (
        round((supported_claims / total_claims) * 100, 2)
        if total_claims > 0
        else None
    )

    return {
        "total_claims": total_claims,

        # Existing fields: preserved.
        "supported_claims": supported_claims,
        "insufficient_evidence_claims": insufficient_evidence_claims,
        "unverifiable_claims": unverifiable_claims,
        "semantic_grounding_score": semantic_grounding_score,

        # New five-label counters.
        "partially_supported_claims": semantic_label_counts[
            "partially_supported"
        ],
        "contradicted_claims": semantic_label_counts[
            "contradicted"
        ],
        "unsupported_claims": semantic_label_counts[
            "unsupported"
        ],
        "semantic_label_counts": semantic_label_counts,

        "score_type": "semantic_judgement",
        "semantic_verification": any(
            item["semantic_label"] is not None
            for item in claim_results
        ),
        "claim_results": claim_results
    }

