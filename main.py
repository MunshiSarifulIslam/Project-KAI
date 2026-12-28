
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from generation.answer_generator import generate_answer
from core.runtime_config import load_retrieval_settings
from core.operations import record_event


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing from .env")

client = genai.Client(api_key=api_key)

QUERY_ANALYSIS_MODEL = "gemini-3.1-flash-lite"

retrieval_settings = load_retrieval_settings()
RETRIEVAL_STRATEGY = retrieval_settings.strategy
TOP_K = retrieval_settings.top_k


# ============================================================
# 2. QUERY ANALYSIS RESPONSE MODEL
# ============================================================

class QueryAnalysis(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    intent: str = Field(min_length=1)

    requires_wiki: bool

    search_queries: list[str]

    can_answer_without_wiki: bool

    reason: str = Field(min_length=1)


# ============================================================
# 3. KAI QUERY ANALYSIS INSTRUCTION
# ============================================================

QUERY_ANALYSIS_INSTRUCTION = """
You are KAI (Knowledge AI Intelligence).

KAI is an intelligent Wiki assistant designed to help
developers quickly find information from project documentation.

Analyze developer questions and determine:

1. The intent of the question.
2. Whether project Wiki information is required.
3. Useful search keywords for finding relevant Wiki documents.
4. Whether the question can be answered without
   project-specific documentation.

Rules:

- Do not invent project information.
- Project-specific questions require Wiki information.
- Generate relevant search keywords, not answers.
- Return only valid JSON matching the requested structure.
"""


# ============================================================
# 4. ANALYZE DEVELOPER QUESTION
# ============================================================

def analyze_query(question: str) -> QueryAnalysis:
    """
    Analyze the developer question using Gemini.

    Returns a validated QueryAnalysis object.
    """

    if not question or not question.strip():
        raise ValueError("Developer question cannot be empty.")

    prompt = f"""
Analyze the following developer question for KAI.

Developer Question:
{question}

Return a JSON object with these fields:

{{
    "intent": "string",
    "requires_wiki": true,
    "search_queries": ["string"],
    "can_answer_without_wiki": false,
    "reason": "string"
}}

Do not answer the developer's question yet.
Only analyze the question and prepare it for Wiki search.
"""

    print("\nKAI is analyzing the query...", flush=True)

    response = client.models.generate_content(
        model=QUERY_ANALYSIS_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=QUERY_ANALYSIS_INSTRUCTION,
            temperature=0.2,
            response_mime_type="application/json",
            max_output_tokens=1024
        )
    )

    if not response.text:
        raise RuntimeError(
            "Gemini returned an empty query-analysis response."
        )

    result = QueryAnalysis.model_validate_json(response.text)

    return result


# ============================================================
# 5. DISPLAY QUERY ANALYSIS
# ============================================================

def display_query_analysis(result: QueryAnalysis) -> None:

    print("\n========== KAI QUERY ANALYSIS ==========\n")

    print("Intent:", result.intent)
    print("Requires Wiki:", result.requires_wiki)
    print(
        "Can answer without Wiki:",
        result.can_answer_without_wiki
    )
    print("Search Queries:", result.search_queries)
    print("Reason:", result.reason)


# ============================================================
# 6. RUN KAI PIPELINE
# ============================================================

def _run_kai(question: str) -> dict:
    """
    Main KAI execution pipeline.

    1. Analyze developer question.
    2. Determine whether Wiki retrieval is required.
    3. Retrieve relevant Wiki chunks using BM25.
    4. Generate a grounded answer.
    5. Display source information.
    """

    # --------------------------------------------------------
    # STEP 1: QUERY ANALYSIS
    # --------------------------------------------------------

    analysis = analyze_query(question)

    display_query_analysis(analysis)

    # --------------------------------------------------------
    # STEP 2: WIKI REQUIREMENT DECISION
    # --------------------------------------------------------

    if not analysis.requires_wiki:

        print("\n========== KAI RESPONSE ==========\n")

        message = (
            "This question does not require project Wiki "
            "retrieval based on the query analysis."
        )

        print(message)

        return {
            "question": question,
            "query_analysis": analysis.model_dump(),
            "answer": message,
            "sources": [],
            "retrieval_strategy": None
        }

    # --------------------------------------------------------
    # STEP 3: RETRIEVE AND GENERATE ANSWER
    # --------------------------------------------------------

    print("\nKAI is preparing the Wiki-grounded answer...")

    result = generate_answer(
        question=question,
        top_k=TOP_K,
        retrieval_strategy=RETRIEVAL_STRATEGY,
        search_queries=analysis.search_queries
    )

    # --------------------------------------------------------
    # STEP 4: DISPLAY ANSWER
    # --------------------------------------------------------

    print("\n========== KAI ANSWER ==========\n")

    print(result["answer"])

    if result.get("citation_coverage") and not result["citation_coverage"]["passed"]:
        print("\nWarning: Some citations could not be verified for placement.")

    # --------------------------------------------------------
    # STEP 5: DISPLAY SOURCES
    # --------------------------------------------------------

    print("\n========== KAI SOURCES ==========\n")

    for source in result["sources"]:

        print(f"Source ID: {source['source_id']}")
        print(f"Document: {source['document_title']}")
        print(f"Section: {source['section_heading']}")
        print(f"Chunk ID: {source['chunk_id']}")
        print(f"Source URL: {source['source_url']}")

        print("-" * 55)

    print("\n========== KAI EXECUTION COMPLETED ==========")

    return {
        "question": question,
        "query_analysis": analysis.model_dump(),
        **result
    }


def run_kai(question: str) -> dict:
    """Run the CLI pipeline and record operational metadata only."""
    started = time.monotonic()
    try:
        result = _run_kai(question)
    except (Exception, KeyboardInterrupt) as error:
        record_event(
            "answer_failed", duration_ms=round((time.monotonic() - started) * 1000),
            error_type=type(error).__name__,
        )
        raise
    record_event(
        "answer_completed",
        duration_ms=round((time.monotonic() - started) * 1000),
        status=result.get("grounding", {}).get("status", "not_required"),
        source_count=len(result.get("sources", [])),
    )
    return result


# ============================================================
# 7. APPLICATION ENTRY POINT
# ============================================================

def main():

    print("\n========================================")
    print("       KAI - KNOWLEDGE AI INTELLIGENCE")
    print("========================================")

    question = input(
        "\nAsk KAI your developer question:\n> "
    ).strip()

    if not question:
        print("\nPlease enter a valid question.")
        return

    try:
        run_kai(question)

    except ValidationError as error:

        print("\nKAI query analysis validation failed.")
        print(error)

    except Exception as error:

        print(f"\nKAI execution failed: {error}")


if __name__ == "__main__":
    main()
