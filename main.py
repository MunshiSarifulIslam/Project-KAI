
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing from .env")


# ==========================================
# 2. INITIALIZE GEMINI CLIENT
# ==========================================

client = genai.Client(
    api_key=api_key
)

MODEL = "gemini-3.5-flash-lite"


# ==========================================
# 3. PYDANTIC RESPONSE MODEL
# ==========================================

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


# ==========================================
# 4. KAI SYSTEM INSTRUCTION
# ==========================================

system_instruction = """
You are KAI (Knowledge AI Intelligence).

KAI is an intelligent Wiki assistant designed to help developers
quickly find information from project documentation.

Your task is to analyze developer questions.

Determine:
1. The intent of the question.
2. Whether the project Wiki needs to be searched.
3. Useful search keywords for finding relevant Wiki documents.
4. Whether the question can be answered without project-specific documentation.

Rules:
- Do not invent project information.
- Project-specific questions require Wiki information.
- Generate relevant search keywords, not answers invented from assumptions.
- Return only valid JSON matching the requested structure.
"""


# ==========================================
# 5. DEVELOPER QUESTION
# ==========================================

question = """
How does authentication work in our application?
Where do we store tokens and how do we refresh them?
"""


# ==========================================
# 6. PREPARE QUERY ANALYSIS PROMPT
# ==========================================

prompt = f"""
Analyze the following developer question for KAI.

Developer Question:
{question}

Return a JSON object with the following fields:

{{
    "intent": "string",
    "requires_wiki": true,
    "search_queries": ["string"],
    "can_answer_without_wiki": false,
    "reason": "string"
}}

Do not answer the developer's question yet.
Your job is only to analyze the question and prepare it for Wiki search.
"""


# ==========================================
# 7. ANALYZE DEVELOPER QUESTION
# ==========================================

print("KAI is analyzing the query...", flush=True)

start_time = time.time()

try:

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            response_mime_type="application/json",
            max_output_tokens=1024
        )
    )

    elapsed_time = time.time() - start_time

    response_text = response.text

    # Validate Gemini JSON using Pydantic
    result = QueryAnalysis.model_validate_json(response_text)

    print("\n========== KAI QUERY ANALYSIS ==========\n")

    print("Intent:", result.intent)
    print("Requires Wiki:", result.requires_wiki)
    print("Can answer without Wiki:", result.can_answer_without_wiki)
    print("Search Queries:", result.search_queries)
    print("Reason:", result.reason)

    print(f"\nResponse time: {elapsed_time:.2f} seconds")


except ValidationError as e:

    print("\nKAI response failed Pydantic validation.")
    print(e)

except Exception as e:

    print(f"\nError: {e}")


# ==========================================
# 8. PYDANTIC INVALID DATA TEST
# ==========================================

print("\n========== PYDANTIC VALIDATION TEST ==========\n")

invalid_json = """
{
    "intent": "authentication",
    "requires_wiki": "yes",
    "search_queries": "token storage",
    "can_answer_without_wiki": false,
    "reason": "Project-specific question"
}
"""

try:

    test_result = QueryAnalysis.model_validate_json(invalid_json)

    print("Validation successful:", test_result)

except ValidationError as e:

    print("Validation failed as expected!")
    print(e)
