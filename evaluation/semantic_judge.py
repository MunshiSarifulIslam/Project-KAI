
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from evaluation.semantic_judge_contract import (
    validate_judge_response
)
from core.gemini_client import generate_content

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

JUDGE_MODEL = "gemini-3.5-flash-lite"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found in project's .env file."
    )

client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(
        timeout=300000
    )
)


# ============================================================
# 2. SEMANTIC JUDGE PROMPT
# ============================================================

JUDGE_SYSTEM_PROMPT = """
You are an expert semantic grounding evaluator for an
enterprise Retrieval-Augmented Generation system.

Your responsibility is to determine whether a given claim
is supported by the supplied source evidence.

Evaluate meaning, not just exact wording.

You must use ONLY the supplied source evidence.

SEMANTIC LABELS:

1. supported
   The source evidence clearly supports the entire claim.
   Paraphrases and equivalent wording are acceptable.

2. partially_supported
   The evidence supports only some parts of the claim.
   At least one meaningful detail is missing or unverified.

3. contradicted
   The source explicitly states information that conflicts
   with the claim.

4. unsupported
   The source does not provide evidence supporting the claim,
   but it also does not explicitly contradict it.

5. unverifiable
   The source evidence is absent, empty, corrupted, or
   insufficient to make a reliable judgment.

IMPORTANT DISTINCTIONS:

- Do not classify a paraphrase as unsupported merely because
  its wording differs from the source.
- Do not classify missing information as contradicted.
- Do not classify partial support as full support.
- A contradicted claim must have explicit conflicting
  evidence in the supplied source.
- Never use general knowledge to fill missing information.
- Do not invent evidence or quote text absent from the source.
- supporting_evidence must contain relevant source text.
- For unverifiable results, supporting_evidence must be [].

CONFIDENCE:

Return a confidence value between 0.0 and 1.0.
Confidence represents certainty in the selected label.

Return valid JSON only.
"""


# ============================================================
# 3. BUILD JUDGE PROMPT
# ============================================================

def build_judge_prompt(
    case_id,
    claim,
    source_contents
):
    return f"""
Evaluate the following claim against the supplied evidence.

CASE ID:
{case_id}

CLAIM:
{claim}

SOURCE EVIDENCE:
{json.dumps(source_contents, indent=2)}

Return exactly this JSON structure:

{{
    "case_id": "{case_id}",
    "label": "supported",
    "reason": "Explain the semantic comparison.",
    "supporting_evidence": [
        "Exact relevant source statement."
    ],
    "missing_information": [],
    "confidence": 0.95
}}

Rules:
- Use exactly one of the five allowed semantic labels.
- Keep the case_id exactly as supplied.
- Do not invent source evidence.
- Return an empty supporting_evidence list for unverifiable.
- Explain missing details when partially_supported.
- Explain the explicit conflict when contradicted.
"""


# ============================================================
# 4. RUN SEMANTIC JUDGE
# ============================================================

def judge_claim(
    case_id,
    claim,
    source_contents
):
    """
    Evaluate one claim using Gemini.

    This function performs one Gemini generation call.
    It does not run retrieval or the RAG pipeline.
    """

    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id must be a non-empty string.")

    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim must be a non-empty string.")

    if not isinstance(source_contents, list):
        raise ValueError("source_contents must be a list.")

    if not source_contents:
        return validate_judge_response({
            "case_id": case_id,
            "label": "unverifiable",
            "reason": "No source evidence was supplied.",
            "supporting_evidence": [],
            "missing_information": [
                "Source evidence is unavailable."
            ],
            "confidence": 1.0
        }, expected_case_id=case_id)

    if not all(
        isinstance(source, str) and source.strip()
        for source in source_contents
    ):
        raise ValueError(
            "Every source must be a non-empty string."
        )

    prompt = build_judge_prompt(
        case_id=case_id,
        claim=claim,
        source_contents=source_contents
    )

    response = generate_content(
        prompt=prompt,
        model=JUDGE_MODEL,
        config=types.GenerateContentConfig(
            system_instruction=JUDGE_SYSTEM_PROMPT,
            temperature=0,
            response_mime_type="application/json"
        )
    )

    response_text = response.text

    if not response_text:
        raise RuntimeError(
            "Gemini returned an empty semantic judge response."
        )

    try:
        raw_result = json.loads(response_text)

    except json.JSONDecodeError as error:
        raise ValueError(
            "Gemini returned invalid JSON."
        ) from error

    validated_result = validate_judge_response(
        raw_result,
        expected_case_id=case_id
    )

    return validated_result
