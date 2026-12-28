
import os
import json
import re
import argparse
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from generation.answer_generator import generate_answer, GENERATION_MODEL
from generation.answer_quality import check_citation_coverage

from evaluation.citation_grounding import (
    extract_cited_claims,
    map_claims_to_sources,
    evaluate_semantic_citation_grounding
)
from core.gemini_client import generate_content
from core.runtime_config import load_retrieval_settings

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_CASES_FILE = PROJECT_ROOT / "evaluation" / "test_cases.json"

load_dotenv(PROJECT_ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

JUDGE_MODEL = "gemini-3.1-flash-lite"

# Semantic citation grounding is optional.
# Enable only when you intentionally want Gemini to judge cited claims.
ENABLE_SEMANTIC_GROUNDING = True

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your project's .env file."
    )

client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(
        timeout=300000
    )
)


# ============================================================
# 2. LOAD TEST CASES
# ============================================================

def load_test_cases():
    """Load evaluation test cases from JSON."""

    with open(TEST_CASES_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["test_cases"]


def select_test_cases(test_cases, requested_ids=None):
    """Select cases by ID while preserving the suite's declared order."""

    if not requested_ids:
        return list(test_cases)

    requested = {
        case_id.strip()
        for value in requested_ids
        for case_id in value.split(",")
        if case_id.strip()
    }
    available = {case["id"] for case in test_cases}
    unknown = sorted(requested - available)

    if unknown:
        raise ValueError(
            "Unknown RAG case ID(s): " + ", ".join(unknown)
        )

    return [case for case in test_cases if case["id"] in requested]


def build_evaluation_summary(results, configuration=None):
    """Build a stable JSON-serializable summary from case outcomes."""

    counts = {status: 0 for status in ("passed", "failed", "blocked")}

    for result in results:
        counts[result["status"]] += 1

    completed = counts["passed"] + counts["failed"]
    return {
        "total_tests": len(results),
        "passed_tests": counts["passed"],
        "failed_tests": counts["failed"],
        "blocked_tests": counts["blocked"],
        "completed_tests": completed,
        "pass_rate": (
            counts["passed"] / completed if completed else None
        ),
        "configuration": configuration or {},
        "results": results,
    }


def has_semantic_quota_failure(grounding_results):
    """Detect quota failures reported per claim by the semantic judge."""

    if not grounding_results:
        return False

    return any(
        "daily request quota" in item.get("reason", "").lower()
        for item in grounding_results.get("claim_results", [])
    )


def semantic_judge_failure_reason(grounding_results):
    """Return the first claim-level judge API failure, if present."""

    if not grounding_results:
        return None

    for item in grounding_results.get("claim_results", []):
        reason = item.get("reason", "")
        if isinstance(reason, str) and reason.lower().startswith(
            "semantic evaluator failed:"
        ):
            return reason

    return None


def generate_evaluation_answer(question, settings=None):
    """Generate an evaluation answer with the configured production retriever."""

    settings = settings or load_retrieval_settings()
    search_queries = None
    if settings.strategy == "bm25_rrf":
        # Match the application pipeline when evaluating multi-query retrieval.
        from main import analyze_query
        search_queries = analyze_query(question).search_queries
    return generate_answer(
        question,
        top_k=settings.top_k,
        retrieval_strategy=settings.strategy,
        **({"search_queries": search_queries} if search_queries is not None else {}),
    )


# ============================================================
# 3. ABSTENTION DETECTION
# ============================================================

def detects_abstention(answer):
    """
    Detect whether KAI explicitly refuses or is unable to answer
    based on the available Wiki context.

    Only inspect the beginning of the answer so that a limitation
    mentioned after a substantive answer does not count as abstention.
    """

    if not isinstance(answer, str) or not answer.strip():
        return True

    answer_start = answer.strip().lower()

    # Explicit abstention statements that indicate the answer
    # cannot be provided.
    abstention_patterns = [
        r"^i cannot answer\b",
        r"^i can't answer\b",
        r"^i am unable to answer\b",
        r"^i'm unable to answer\b",

        r"^the provided context does not contain",
        r"^the provided wiki context does not contain",
        r"^the provided wiki documentation does not contain",
        r"^the provided documentation does not contain",
        r"^the wiki context does not contain",
        r"^the available wiki context does not contain",

        r"^there is insufficient information",
        r"^there isn't enough information",
        r"^there is not enough information",

        r"^the provided context does not provide",
        r"^the wiki does not provide information",
        r"^i cannot determine from the provided context",
        r"^this information is not available in the provided context",
        r"^based on the retrieved wiki context, information regarding .+ is missing",
        r"^the requested (?:weather|information|data) is not available",
        r"^i (?:could not|couldn't) find (?:relevant )?(?:weather|information|data)",
        r"^the available wiki (?:context|documentation) does not (?:contain|include|cover)",
        r"^the provided wiki documentation does not (?:contain|include|cover)",
        r"^the wiki does not (?:contain|provide|include) (?:weather|information|data)",
    ]

    return any(
        re.search(pattern, answer_start)
        for pattern in abstention_patterns
    )


# ============================================================
# 4. DOCUMENT-LEVEL RETRIEVAL EVALUATION
# ============================================================

def evaluate_retrieval(expected_documents, sources):
    """
    Calculate document-level retrieval recall.

    Recall =
        Retrieved expected documents / Total expected documents
    """

    if not expected_documents:
        return None, []

    retrieved_documents = {
        source.get("document_title")
        for source in sources
        if source.get("document_title")
    }

    matched_documents = [
        document
        for document in expected_documents
        if document in retrieved_documents
    ]

    recall = len(matched_documents) / len(expected_documents)

    return recall, matched_documents


# ============================================================
# 5. CHUNK-LEVEL RETRIEVAL EVALUATION
# ============================================================

def evaluate_chunk_retrieval(expected_chunk_ids, sources):
    """
    Calculate chunk-level retrieval recall.

    Recall =
        Retrieved expected chunks / Total expected chunks
    """

    if not expected_chunk_ids:
        return None, []

    retrieved_chunk_ids = {
        source.get("chunk_id")
        for source in sources
        if source.get("chunk_id")
    }

    matched_chunks = [
        chunk_id
        for chunk_id in expected_chunk_ids
        if chunk_id in retrieved_chunk_ids
    ]

    recall = len(matched_chunks) / len(expected_chunk_ids)

    return recall, matched_chunks


# ============================================================
# 6. CITATION EVALUATION
# ============================================================

def evaluate_citations(answer, sources, require_citation=False):
    """
    Verify whether citation IDs used in the answer refer to
    sources supplied to the LLM.

    Optionally require at least one citation for answerable questions.
    """

    citation_groups = re.findall(
        r"\[((?:S\d+)(?:\s*,\s*S\d+)*)\]",
        answer
    )
    used_citations = {
        f"S{number}"
        for group in citation_groups
        for number in re.findall(r"S(\d+)", group)
    }

    available_citations = {
        source.get("source_id")
        for source in sources
        if source.get("source_id")
    }

    valid_citations = used_citations.intersection(
        available_citations
    )

    invalid_citations = used_citations - available_citations

    citation_validity = (
        len(invalid_citations) == 0
    )

    citation_present = (
        bool(used_citations) or not require_citation
    )

    return {
        "used": sorted(used_citations),
        "valid": sorted(valid_citations),
        "invalid": sorted(invalid_citations),
        "is_valid": citation_validity,
        "citation_present": citation_present,
        "passed": citation_validity and citation_present
    }


# ============================================================
# 7. ANSWERABILITY EVALUATION
# ============================================================

def evaluate_answerability(answer, should_be_answerable):
    """
    Check whether KAI answered or abstained as expected.
    """

    abstained = detects_abstention(answer)

    if should_be_answerable:
        passed = not abstained
    else:
        passed = abstained

    return {
        "abstained": abstained,
        "expected_answerable": should_be_answerable,
        "passed": passed
    }


# ============================================================
# 8. LLM-AS-A-JUDGE: FACT COVERAGE
# ============================================================

def evaluate_fact_coverage(question, answer, expected_facts):
    """
    Use Gemini as an evaluator to check whether the generated
    answer covers each expected fact.

    This evaluates coverage, not factual correctness or
    whether the answer is supported by retrieved evidence.
    """

    if not expected_facts:
        return {
            "total_facts": 0,
            "covered_facts": 0,
            "coverage": None,
            "details": []
        }

    prompt = f"""
You are evaluating the completeness of an AI-generated answer.

Question:
{question}

Generated Answer:
{answer}

Expected Facts:
{json.dumps(expected_facts, indent=2)}

Your task:
Evaluate whether the generated answer explicitly or clearly
communicates each expected fact.

Rules:
1. Evaluate each fact independently.
2. Do not assume a fact is covered if it is only implied vaguely.
3. Do not reward information that is unrelated to the expected fact.
4. Do not judge whether the expected fact itself is true.
5. Copy each expected fact exactly. For covered facts, quote a
   verbatim excerpt from the generated answer as evidence. Copy a
   contiguous substring including any formatting and citations within
   that excerpt. Do not paraphrase, splice sentences or add ellipses.
6. Return valid JSON only.

Required JSON structure:

{{
    "facts": [
        {{
            "fact": "Expected fact",
            "covered": true,
            "evidence": "Relevant sentence from the generated answer"
        }}
    ]
}}

Return exactly one result for every expected fact.
Use false when the answer does not cover the fact.
"""

    try:
        response = generate_content(
            model=JUDGE_MODEL,
            prompt=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json"
            )
        )

        result = json.loads(response.text)

        details = result.get("facts", [])
        if not isinstance(details, list) or len(details) != len(expected_facts):
            raise ValueError("Fact judge must return one result per expected fact.")
        if any(
            not isinstance(item, dict)
            or not isinstance(item.get("covered"), bool)
            or not isinstance(item.get("fact"), str)
            for item in details
        ):
            raise ValueError("Fact judge returned an invalid result.")
        if sorted(item["fact"] for item in details) != sorted(expected_facts):
            raise ValueError("Fact judge returned missing or duplicate facts.")
        normalized_answer = " ".join(answer.split())
        for item in details:
            evidence = item.get("evidence")
            if item["covered"] and (
                not isinstance(evidence, str)
                or not evidence.strip()
                or " ".join(evidence.split()) not in normalized_answer
            ):
                raise ValueError("Covered fact lacks a verbatim answer excerpt.")

        covered_count = sum(
            1 for item in details
            if item.get("covered") is True
        )

        total_facts = len(expected_facts)

        coverage = covered_count / total_facts

        return {
            "total_facts": total_facts,
            "covered_facts": covered_count,
            "coverage": coverage,
            "details": details
        }

    except Exception as error:
        print(f"Fact coverage evaluation error: {error}")

        return {
            "total_facts": len(expected_facts),
            "covered_facts": 0,
            "coverage": None,
            "details": [],
            "error": str(error)
        }


# ============================================================
# 9. RETRIEVAL CONFIDENCE
# ============================================================

def calculate_retrieval_confidence(sources):
    """
    Return the highest similarity score among retrieved chunks.
    """

    if not sources:
        return None

    scores = [
        source.get("similarity_score")
        for source in sources
        if isinstance(source.get("similarity_score"), (int, float))
    ]

    if not scores:
        return None

    return max(scores)


# ============================================================
# 10. DISPLAY FACT COVERAGE
# ============================================================

def display_fact_coverage(fact_results):
    """Display individual expected fact evaluation results."""

    coverage = fact_results.get("coverage")

    if coverage is None:
        print("Fact Coverage: N/A")
        return

    print(
        f"Fact Coverage: "
        f"{fact_results['covered_facts']}/"
        f"{fact_results['total_facts']} "
        f"({coverage:.0%})"
    )

    for item in fact_results["details"]:

        status = (
            "COVERED"
            if item.get("covered") is True
            else "MISSING"
        )

        print(f"  [{status}] {item.get('fact', '')}")

        evidence = item.get("evidence")

        if evidence:
            print(f"      Evidence: {evidence}")


# ============================================================
# 11. DISPLAY SEMANTIC GROUNDING
# ============================================================
 

def display_semantic_grounding(
    grounding_results,
    error=None,
    enabled=False
):
    """Display semantic citation grounding results."""

    print("\n--- Semantic Citation Grounding ---")

    if not enabled:
        print("Semantic Grounding: DISABLED")
        return

    if error:
        print(f"Semantic Grounding: ERROR - {error}")
        return

    if grounding_results is None:
        print("Semantic Grounding: N/A")
        return

    print(f"Total Claims: {grounding_results['total_claims']}")

    score = grounding_results["semantic_grounding_score"]

    if score is not None:
        print(f"Semantic Grounding Score: {score}%")
    else:
        print("Semantic Grounding Score: N/A")

    print("\nFive-Label Classification:")

    for label, count in grounding_results["semantic_label_counts"].items():
        print(f"  {label}: {count}")

    print("\nIndividual Claim Results:")

    for item in grounding_results["claim_results"]:
        print(f"\nClaim: {item['claim']}")
        print(f"  Semantic Label: {item['semantic_label']}")
        print(f"  Legacy Status: {item['status']}")
        print(f"  Reason: {item['reason']}")

        if item.get("confidence") is not None:
            print(f"  Confidence: {item['confidence']}")

        if item.get("supporting_evidence"):
            print(f"  Supporting Evidence: {item['supporting_evidence']}")

        if item.get("missing_information"):
            print(f"  Missing Information: {item['missing_information']}")


# ============================================================
# 11. RUN EVALUATION
# ============================================================

def run_evaluation(test_cases=None, report_path=None):

    test_cases = (
        load_test_cases() if test_cases is None else list(test_cases)
    )
    retrieval_settings = load_retrieval_settings()
    run_configuration = {
        "retrieval_strategy": retrieval_settings.strategy,
        "top_k": retrieval_settings.top_k,
        "generation_model": GENERATION_MODEL,
        "semantic_judge_model": JUDGE_MODEL,
        "semantic_grounding_enabled": ENABLE_SEMANTIC_GROUNDING,
    }

    total_tests = len(test_cases)
    passed_tests = 0
    failed_tests = 0
    blocked_tests = 0
    failed_test_details = []
    case_results = []

    print("\n========== KAI RAG EVALUATION ==========\n")

    for test_case in test_cases:

        test_id = test_case["id"]
        question = test_case["question"]

        expected_documents = test_case.get(
            "expected_source_documents", []
        )

        expected_chunk_ids = test_case.get(
            "expected_chunk_ids", []
        )

        expected_facts = test_case.get(
            "expected_facts", []
        )

        should_be_answerable = test_case.get(
            "should_be_answerable", True
        )

        print("\n--------------------------------------------")
        print(f"Test ID: {test_id}")
        print(f"Question: {question}")
        print("--------------------------------------------")

        # ----------------------------------------------------
        # A. GENERATE ANSWER
        # ----------------------------------------------------

        try:
            result = generate_evaluation_answer(
                question,
                settings=retrieval_settings,
            )

            answer = result["answer"]
            sources = result["sources"]

            if result.get("grounding", {}).get("status") == "verification_unavailable":
                blocked_tests += 1
                case_results.append({
                    "case_id": test_id,
                    "status": "blocked",
                    "reason": "Answer evidence verification was unavailable.",
                })
                print("RESULT: BLOCKED - Answer evidence verification unavailable")
                continue

        except Exception as error:

            print(f"ERROR: Answer generation failed: {error}")
            print("RESULT: BLOCKED - Answer generation unsuccessful")

            blocked_tests += 1
            case_results.append({
                "case_id": test_id,
                "status": "blocked",
                "reason": str(error),
            })

            print("--------------------------------------------")
            continue

        # ----------------------------------------------------
        # B. DISPLAY GENERATED ANSWER
        # ----------------------------------------------------

        print("\nGenerated Answer:")
        print(answer)
        print("Answer Grounding:", result.get("grounding", {}).get("status", "not reported"))

        # ----------------------------------------------------
        # C. DOCUMENT-LEVEL RETRIEVAL
        # ----------------------------------------------------

        document_recall, matched_documents = evaluate_retrieval(
            expected_documents,
            sources
        )

        print("\n--- Retrieval Evaluation ---")

        if document_recall is not None:

            print(
                f"Document Recall: "
                f"{len(matched_documents)}/"
                f"{len(expected_documents)} "
                f"({document_recall:.0%})"
            )

            print("Matched Documents:", matched_documents)

        else:
            print("Document Recall: N/A")

        # ----------------------------------------------------
        # D. CHUNK-LEVEL RETRIEVAL
        # ----------------------------------------------------

        chunk_recall, matched_chunks = evaluate_chunk_retrieval(
            expected_chunk_ids,
            sources
        )

        if chunk_recall is not None:

            print(
                f"Chunk Recall: "
                f"{len(matched_chunks)}/"
                f"{len(expected_chunk_ids)} "
                f"({chunk_recall:.0%})"
            )

            print("Matched Chunks:", matched_chunks)

            missing_chunks = [
                chunk_id
                for chunk_id in expected_chunk_ids
                if chunk_id not in matched_chunks
            ]

            if missing_chunks:
                print("Missing Chunks:", missing_chunks)

        else:
            print("Chunk Recall: N/A (No expected chunks)")

        # ----------------------------------------------------
        # E. CITATION VALIDATION
        # ----------------------------------------------------

        citation_results = evaluate_citations(
            answer,
            sources,
            require_citation=should_be_answerable
        )
        citation_coverage = check_citation_coverage(answer, sources)

        print("\n--- Citation Evaluation ---")

        print("Used Citations:", citation_results["used"])
        print("Valid Citations:", citation_results["valid"])
        print("Invalid Citations:", citation_results["invalid"])

        print(
            "Citation Validity:",
            "PASS" if citation_results["is_valid"] else "FAIL"
        )

        print(
            "Citation Requirement:",
            "PASS" if citation_results["citation_present"] else "FAIL"
        )
        print(
            "Citation Placement:",
            "PASS" if citation_coverage["passed"] else "FAIL",
        )


        # ----------------------------------------------------
        # F. SEMANTIC CITATION GROUNDING
        # ----------------------------------------------------

        semantic_grounding_results = None
        semantic_grounding_error = None

        if ENABLE_SEMANTIC_GROUNDING:

            try:
                from evaluation.semantic_judge import judge_claim

                claims = extract_cited_claims(answer)

                mapped_claims = map_claims_to_sources(
                    claims,
                    sources
                )

                claim_counter = {"value": 0}

                def semantic_evaluator(claim, source_contents):
                    claim_counter["value"] += 1
                    print(
                        f"\n[Semantic Judge] Evaluating claim "
                        f"{claim_counter['value']} for {test_id}:",
                        flush=True
                    )
                    print(f"  Claim: {claim}", flush=True)
                    result = judge_claim(
                        case_id=test_id,
                        claim=claim,
                        source_contents=source_contents
                    )
                    print(
                        f"  Result: {result.get('label', 'unknown')}",
                        flush=True
                    )
                    return result

                semantic_grounding_results = (
                    evaluate_semantic_citation_grounding(
                        mapped_claims,
                        semantic_evaluator
                    )
                )

            except Exception as error:
                semantic_grounding_error = str(error)

            if semantic_grounding_results:
                if has_semantic_quota_failure(semantic_grounding_results):
                    semantic_grounding_error = (
                        "Gemini daily request quota was exhausted during "
                        "semantic grounding."
                    )
                else:
                    semantic_grounding_error = semantic_judge_failure_reason(
                        semantic_grounding_results
                    )

        display_semantic_grounding(
            semantic_grounding_results,
            error=semantic_grounding_error,
            enabled=ENABLE_SEMANTIC_GROUNDING
        )


        # ----------------------------------------------------
        # G. ANSWERABILITY / ABSTENTION
        # ----------------------------------------------------

        answerability_results = evaluate_answerability(
            answer,
            should_be_answerable
        )

        print("\n--- Answerability Evaluation ---")

        print(
            "Expected Answerable:",
            should_be_answerable
        )

        print(
            "KAI Abstained:",
            answerability_results["abstained"]
        )

        print(
            "Answerability:",
            "PASS" if answerability_results["passed"] else "FAIL"
        )

        # ----------------------------------------------------
        # G. FACT COVERAGE
        # ----------------------------------------------------

        print("\n--- Fact Coverage Evaluation ---")

        fact_results = evaluate_fact_coverage(
            question,
            answer,
            expected_facts
        )

        display_fact_coverage(fact_results)

        # ----------------------------------------------------
        # H. RETRIEVAL CONFIDENCE
        # ----------------------------------------------------

        confidence = calculate_retrieval_confidence(sources)

        print("\n--- Retrieval Confidence ---")

        if confidence is not None:
            print(f"Highest Similarity Score: {confidence:.4f}")
        else:
            print("Highest Similarity Score: N/A")

        # ----------------------------------------------------
        # I. OVERALL TEST RESULT
        # ----------------------------------------------------


        # Document-level retrieval must be complete.
        document_recall_passed = (
            document_recall is None
            or document_recall == 1.0
        )

        # Chunk-level retrieval must also be complete.
        chunk_recall_passed = (
            chunk_recall is None
            or chunk_recall == 1.0
        )

        retrieval_passed = (
            document_recall_passed
            and chunk_recall_passed
        )

        # Citation validation.
        citation_passed = (
            citation_results["passed"]
            and (not should_be_answerable or citation_coverage["passed"])
        )

        # Semantic grounding is mandatory for answerable questions
        # when the feature is enabled.
        semantic_grounding_passed = True

        if ENABLE_SEMANTIC_GROUNDING and should_be_answerable:

            if (
                semantic_grounding_results is None
                or semantic_grounding_error is not None
            ):
                semantic_grounding_passed = False

            else:
                claim_results = semantic_grounding_results.get(
                    "claim_results", []
                )

                semantic_grounding_passed = (
                    len(claim_results) > 0
                    and all(
                        item.get("semantic_label") == "supported"
                        for item in claim_results
                    )
                )

        semantic_judge_blocked = bool(semantic_grounding_error)

        # Final result.
        test_passed = (
            retrieval_passed
            and citation_passed
            and answerability_results["passed"]
            and semantic_grounding_passed
        )


        print("\n--- Overall Test Result ---")

        print(
            "Document Retrieval:",
            "PASS" if document_recall_passed else "FAIL"
        )

        print(
            "Chunk Retrieval:",
            "PASS" if chunk_recall_passed else "FAIL"
        )

        print(
            "Citation Validation:",
            "PASS" if citation_passed else "FAIL"
        )

        print(
            "Semantic Grounding:",
            "PASS" if semantic_grounding_passed else
            "FAIL" if ENABLE_SEMANTIC_GROUNDING and should_be_answerable
            else "SKIPPED"
        )

        print(
            "Answerability:",
            "PASS" if answerability_results["passed"] else "FAIL"
        )

        diagnostics = {
            "fact_coverage": fact_results.get("coverage"),
            "fact_details": fact_results.get("details", []),
            "fact_error": fact_results.get("error"),
            "draft_citations": {
                key: value for key, value in result.get("citation_coverage", {}).items()
                if key.startswith(("draft_", "pre_verification_", "repair_"))
            },
        }

        if semantic_judge_blocked:
            print("RESULT: BLOCKED - Semantic judge could not complete")
            blocked_tests += 1
            case_results.append({
                "case_id": test_id,
                "status": "blocked",
                "reason": semantic_grounding_error,
                "citation_coverage": citation_coverage,
                **diagnostics,
            })

        elif test_passed:
            print("RESULT: PASS")
            passed_tests += 1
            case_results.append({
                "case_id": test_id,
                "status": "passed",
                "grounding": result.get("grounding"),
                "citation_coverage": citation_coverage,
                **diagnostics,
            })
        else:
            print("RESULT: FAIL")
            failed_tests += 1

            failed_components = []

            if not document_recall_passed or not chunk_recall_passed:
                failed_components.append("retrieval")

            if not citation_passed:
                failed_components.append("citation validation")

            if not answerability_results["passed"]:
                failed_components.append("answerability")

            if not semantic_grounding_passed:
                failed_components.append("semantic grounding")

            unsupported_claims = []

            if semantic_grounding_results:
                unsupported_claims = [
                    {
                        "label": item.get("semantic_label", "unknown"),
                        "claim": item.get("claim", "")
                    }
                    for item in semantic_grounding_results.get(
                        "claim_results", []
                    )
                    if item.get("semantic_label") != "supported"
                ]

            failed_test_details.append({
                "test_id": test_id,
                "components": failed_components,
                "claims": unsupported_claims
            })
            case_results.append({
                "case_id": test_id,
                "status": "failed",
                "grounding": result.get("grounding"),
                "components": failed_components,
                "unsupported_claims": unsupported_claims,
                "citation_coverage": citation_coverage,
                **diagnostics,
            })

        print("--------------------------------------------")

    # --------------------------------------------------------
    # J. FINAL EVALUATION SUMMARY
    # --------------------------------------------------------

    completed_tests = passed_tests + failed_tests

    print("\n========== FINAL EVALUATION SUMMARY ==========")

    print(f"Total Tests: {total_tests}")
    print(f"Passed Tests: {passed_tests}")
    print(f"Failed Tests: {failed_tests}")
    print(f"Blocked Tests: {blocked_tests}")
    print(f"Completed Tests: {completed_tests}")

    if completed_tests > 0:
        pass_rate = passed_tests / completed_tests
        print(f"Pass Rate: {pass_rate:.0%}")
    else:
        print("Pass Rate: N/A")

    if failed_test_details:
        print("\nFailed Case Details:")

        for detail in failed_test_details:
            components = ", ".join(detail["components"]) or "evaluation"
            print(f"  {detail['test_id']}: {components}")

            for claim in detail["claims"][:3]:
                claim_text = " ".join(claim["claim"].split())
                if len(claim_text) > 160:
                    claim_text = claim_text[:157] + "..."
                print(f"    [{claim['label']}] {claim_text}")

            remaining = len(detail["claims"]) - 3

            if remaining > 0:
                print(f"    ...and {remaining} more unsupported claims")

    summary = build_evaluation_summary(
        case_results,
        configuration=run_configuration,
    )

    if report_path:
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        with report_file.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)
            file.write("\n")
        print(f"JSON report written to: {report_file}")

    print("===============================================")
    return summary


# ============================================================
# 12. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run all KAI RAG cases or selected cases."
    )
    parser.add_argument(
        "--case",
        action="append",
        metavar="RAG-ID[,RAG-ID...]",
        help="Run selected case IDs; repeat or provide comma-separated IDs.",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="List available case IDs and questions without calling Gemini.",
    )
    parser.add_argument(
        "--model",
        help="Use one Gemini model for generation, verification and both judges for this run.",
    )
    parser.add_argument(
        "--report",
        metavar="PATH",
        help="Write a machine-readable JSON summary to PATH.",
    )
    args = parser.parse_args()

    available_cases = load_test_cases()

    if args.list_cases:
        for case in available_cases:
            print(f"{case['id']}: {case['question']}")
    else:
        try:
            selected_cases = select_test_cases(
                available_cases,
                args.case
            )
        except ValueError as error:
            parser.error(str(error))

        if args.model is not None:
            from generation import answer_generator
            from evaluation import semantic_judge

            model = args.model.strip()
            if not model:
                parser.error("--model cannot be blank")
            # Keep the CLI override local to this evaluator process.
            answer_generator.GENERATION_MODEL = GENERATION_MODEL = model
            semantic_judge.JUDGE_MODEL = JUDGE_MODEL = model

        run_evaluation(selected_cases, report_path=args.report)
