
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from retrieval.semantic_search import search_knowledge
from retrieval.bm25_search import search_knowledge_bm25
from core.gemini_client import generate_content


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

GENERATION_MODEL = "gemini-3.5-flash-lite"

TOP_K = 7

SUPPORTED_RETRIEVAL_STRATEGIES = {
    "semantic",
    "bm25"
}

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)


# =========================================================
# 2. SYSTEM INSTRUCTION
# =========================================================

SYSTEM_PROMPT = """
You are KAI (Knowledge AI Intelligence), an enterprise
engineering Wiki assistant.

Your responsibility is to answer developer questions
using the supplied Wiki context.

=========================================================
STRICT GROUNDING RULES
=========================================================

1. Answer using ONLY the information provided in the
   retrieved Wiki context.

2. Never invent technical details, configurations,
   endpoints, policies, or implementation behaviour.

3. If the context does not contain enough information,
   clearly state that the Wiki does not provide sufficient
   information.

4. If only part of a question is supported, answer the
   supported part and explicitly identify what is missing.

5. Do not confuse different technical concepts.

   For example, distinguish between:
   - Server-side access tokens
   - Server-side refresh tokens
   - Browser-side session cookies

=========================================================
TECHNICAL DETAIL PRESERVATION
=========================================================

6. Preserve important technical details from the Wiki.

   Do not unnecessarily simplify or omit:
   - Security attributes
   - Configuration values
   - Technical identifiers
   - Time limits
   - Implementation constraints
   - Storage policies

7. When the Wiki specifies cookie attributes, explicitly
   include each relevant attribute and its exact value.

8. Preserve exact technical identifiers and their spelling.

9. For storage questions, clearly distinguish:

   - Where sensitive tokens are stored.
   - What information is stored in the browser.
   - What mechanism connects the browser to the backend.

10. For multi-part questions, address every supported
    part instead of answering only the easiest part.

11. Do not assume that a technical property exists unless
    it is explicitly supported by the Wiki context.

=========================================================
ANSWER QUALITY
=========================================================

12. Explain technical concepts clearly and logically.

13. Use numbered steps or bullet points when appropriate.

14. Avoid unnecessary repetition.

15. Prefer precise technical explanations over vague
    statements.

16. Organize answers so developers can understand
    the implementation without ambiguity.

=========================================================
CITATION RULES
=========================================================

17. Add source references inline using the exact format:

    [S1], [S2], [S3], etc.

18. Cite the specific source supporting each technical
    claim whenever possible.

19. Only cite source IDs that actually appear in the
    supplied context.

20. Never fabricate source URLs or document titles.

21. Do not use general knowledge as evidence for
    project-specific answers.

Your goal is to provide accurate, complete, useful,
and evidence-grounded engineering answers.
"""


# =========================================================
# 3. BUILD RETRIEVED CONTEXT
# =========================================================

def build_context(retrieved_chunks: list[dict]) -> str:
    """
    Converts retrieved Wiki chunks into structured
    context for the LLM.

    Each retrieved chunk receives a unique source ID.
    These IDs are subsequently used for citations.
    """

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        source_id = f"S{index}"

        context = f"""
[SOURCE {source_id}]

Document: {chunk.get("document_title", "Unknown")}
Category: {chunk.get("category", "Unknown")}
Section: {chunk.get("section_heading", "Unknown")}
Chunk ID: {chunk.get("chunk_id", "Unknown")}
Source URL: {chunk.get("source_url", "Not available")}

Wiki Content:
{chunk.get("content", "")}
"""

        context_parts.append(context)

    return "\n\n".join(context_parts)


# =========================================================
# 4. BUILD ANSWERING PROMPT
# =========================================================

def build_user_prompt(
    question: str,
    wiki_context: str
) -> str:
    """
    Builds the developer-facing question and
    retrieved Wiki context into the generation prompt.
    """

    return f"""
DEVELOPER QUESTION:

{question}


RETRIEVED WIKI CONTEXT:

{wiki_context}


=========================================================
ANSWERING INSTRUCTIONS
=========================================================

1. Identify every individual part of the developer's
   question.

2. Find the supporting evidence for each part in the
   supplied Wiki context.

3. Answer all supported parts of the question.

4. Preserve exact technical details, security attributes,
   identifiers, and configuration values.

5. When discussing token storage, distinguish server-side
   tokens from browser-side session cookies.

6. If the Wiki specifies cookie security attributes,
   include those attributes explicitly rather than
   describing the cookie as merely secure.

7. Explain the relevant implementation flow in a logical
   sequence when the context supports it.

8. Cite supporting information using the source IDs
   provided in the context.

9. If any requested information is missing, identify
   exactly what is missing.

10. Do not introduce information that is not supported
    by the retrieved Wiki context.

11. Provide a clear, technically accurate answer suitable
    for an enterprise developer.

Generate the final developer-facing answer.
"""


# =========================================================
# 5. BUILD SOURCE METADATA
# =========================================================

def build_source_metadata(
    retrieved_chunks: list[dict]
) -> list[dict]:
    """
    Builds source metadata while preserving the original
    Wiki content and retrieval diagnostics.

    Supports both semantic and BM25 retrieval scores.
    """

    sources = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        sources.append({
            "source_id": f"S{index}",

            "document_title": chunk.get("document_title"),

            "section_heading": chunk.get("section_heading"),

            "source_url": chunk.get("source_url"),

            "chunk_id": chunk.get("chunk_id"),

            "content": chunk.get("content", ""),

            # Semantic retrieval diagnostics
            "similarity_score": chunk.get("similarity_score"),

            "semantic_similarity_score": chunk.get(
                "semantic_similarity_score"
            ),

            "lexical_score": chunk.get("lexical_score"),

            "ranking_score": chunk.get("ranking_score"),

            # BM25 retrieval diagnostics
            "bm25_score": chunk.get("bm25_score"),

            # Additional retrieval information
            "matched_aspects": chunk.get("matched_aspects", [])
        })

    return sources


# =========================================================
# 6. RETRIEVAL ROUTER
# =========================================================

def retrieve_knowledge(
    question: str,
    top_k: int = TOP_K,
    retrieval_strategy: str = "semantic"
) -> list[dict]:
    """
    Selects the retrieval strategy for KAI.

    Supported strategies:

    semantic:
        Existing semantic and aspect-aware retrieval.

    bm25:
        Expanded BM25 retrieval.

    Semantic remains the default strategy.
    """

    strategy = retrieval_strategy.lower().strip()

    if strategy not in SUPPORTED_RETRIEVAL_STRATEGIES:

        raise ValueError(
            f"Unsupported retrieval strategy: {strategy}. "
            f"Supported strategies: "
            f"{', '.join(sorted(SUPPORTED_RETRIEVAL_STRATEGIES))}"
        )

    if strategy == "semantic":

        print("Retrieval strategy: Semantic Search")

        retrieved_chunks = search_knowledge(
            question=question,
            top_k=top_k
        )

    elif strategy == "bm25":

        print("Retrieval strategy: Expanded BM25")

        retrieved_chunks = search_knowledge_bm25(
            question=question,
            top_k=top_k
        )

    return retrieved_chunks


# =========================================================
# 7. GENERATE ANSWER
# =========================================================

def generate_answer(
    question: str,
    top_k: int = TOP_K,
    retrieval_strategy: str = "semantic"
) -> dict:
    """
    Retrieves relevant Wiki chunks and generates
    an evidence-grounded answer using Gemini.

    Pipeline:

        1. Validate developer question.
        2. Select retrieval strategy.
        3. Retrieve relevant Wiki chunks.
        4. Build structured Wiki context.
        5. Build generation prompt.
        6. Generate grounded answer.
        7. Attach source metadata.
    """

    if not question or not question.strip():

        raise ValueError(
            "Developer question cannot be empty."
        )

    if top_k < 1:

        raise ValueError(
            "top_k must be at least 1."
        )

    # -----------------------------------------------------
    # STEP 1: RETRIEVE RELEVANT WIKI CHUNKS
    # -----------------------------------------------------

    print("\nKAI is searching the knowledge base...")

    retrieved_chunks = retrieve_knowledge(
        question=question,
        top_k=top_k,
        retrieval_strategy=retrieval_strategy
    )

    if not retrieved_chunks:

        return {
            "question": question,
            "answer": (
                "I could not find relevant information "
                "in the available Wiki knowledge base."
            ),
            "sources": [],
            "retrieval_strategy": retrieval_strategy
        }

    print(
        f"Retrieved {len(retrieved_chunks)} relevant chunks."
    )

    # -----------------------------------------------------
    # STEP 2: BUILD WIKI CONTEXT
    # -----------------------------------------------------

    wiki_context = build_context(
        retrieved_chunks
    )

    # -----------------------------------------------------
    # STEP 3: BUILD GENERATION PROMPT
    # -----------------------------------------------------

    user_prompt = build_user_prompt(
        question=question,
        wiki_context=wiki_context
    )

    # -----------------------------------------------------
    # STEP 4: GENERATE GROUNDED ANSWER
    # -----------------------------------------------------

    print("KAI is generating an answer...")

    response = generate_content(
        prompt=user_prompt,
        model=GENERATION_MODEL
    )

    answer = response.text

    if not answer:

        raise RuntimeError(
            "Gemini returned an empty response."
        )

    # -----------------------------------------------------
    # STEP 5: PREPARE SOURCE METADATA
    # -----------------------------------------------------

    sources = build_source_metadata(
        retrieved_chunks
    )

    # -----------------------------------------------------
    # STEP 6: RETURN FINAL RESULT
    # -----------------------------------------------------

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieval_strategy": retrieval_strategy.lower().strip()
    }


# =========================================================
# 8. TEST EXECUTION
# =========================================================

if __name__ == "__main__":

    developer_question = (
        "Where does our application store authentication "
        "tokens and how does token refresh work?"
    )

    result = generate_answer(
        question=developer_question,
        top_k=TOP_K,

        # Change to "semantic" to use the existing
        # semantic retrieval pipeline.
        retrieval_strategy="bm25"
    )

    print("\n========== KAI RAG ANSWER ==========\n")

    print("Developer Question:")
    print(result["question"])

    print(
        "\nRetrieval Strategy:",
        result["retrieval_strategy"]
    )

    print("\nKAI Answer:\n")
    print(result["answer"])

    print("\n========== RETRIEVED SOURCES ==========\n")

    for source in result["sources"]:

        print(f"Source ID: {source['source_id']}")

        print(
            f"Document: {source['document_title']}"
        )

        print(
            f"Section: {source['section_heading']}"
        )

        print(
            f"Chunk ID: {source['chunk_id']}"
        )

        print(
            f"Semantic Similarity: "
            f"{source['semantic_similarity_score']}"
        )

        print(
            f"Lexical Score: "
            f"{source['lexical_score']}"
        )

        print(
            f"Hybrid Ranking Score: "
            f"{source['ranking_score']}"
        )

        print(
            f"BM25 Score: "
            f"{source['bm25_score']}"
        )

        print(
            f"URL: {source['source_url']}"
        )

        print("-" * 55)

    print("\n========== GENERATION COMPLETED ==========")
