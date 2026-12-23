
import json
import re
from pathlib import Path
from core.access_control import filter_chunks_by_document_access

from google import genai
from dotenv import load_dotenv
import os


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from the .env file.")

client = genai.Client(api_key=GEMINI_API_KEY)

MODEL = "gemini-embedding-001"
DIMENSIONS = 768

TOP_K = 7

SEMANTIC_WEIGHT = 0.75
LEXICAL_WEIGHT = 0.25

EXPANSION_WEIGHT = 0.35

ASPECT_COVERAGE_BONUS = 0.12

EMBEDDINGS_PATH = (
    Path(__file__).resolve().parent.parent
    / "knowledge_base"
    / "embeddings.json"
)


# ============================================================
# STOP WORDS
# ============================================================

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "do", "does", "did", "how", "what", "where",
    "when", "why", "which", "who", "our", "their",
    "your", "its", "and", "or", "to", "of", "in",
    "on", "for", "with", "from", "by", "can",
    "could", "would", "should", "will", "be",
    "been", "being", "it", "this", "that",
    "we", "they", "them", "application"
}


# ============================================================
# ASPECT DEFINITIONS
# ============================================================



ASPECT_TERMS = {
    "token_storage": {
        "encrypted token bundle",
        "server-side redis",
        "server-side session store",
        "session store",
        "localstorage",
        "sessionstorage",
        "indexeddb",
        "javascript-readable cookies",
        "browser storage"
    },

    "cookie_security": {
        "__host-msi_session",
        "httponly",
        "samesite=lax",
        "max-age=604800",
        "path=/",
        "host-only cookie",
        "cookie attributes",
        "secure; httponly"
    },

    "proactive_renewal": {
        "proactive bff renewal",
        "remaining access token ttl drops below 120 seconds",
        "120 seconds",
        "pre-expiry refresh",
        "per-session distributed mutex",
        "redis concurrency control",
        "concurrent tab refresh storms"
    },

    "token_rotation": {
        "refresh token rotation",
        "reuse detection",
        "spent token hashes",
        "spent refresh token",
        "token family id",
        "single-use refresh token",
        "10-second concurrent-request grace window",
        "revokes every active refresh token in that family"
    },

    "token_lifetime": {
        "15 min hard cap",
        "15 minutes",
        "7 days idle",
        "14 days absolute",
        "access token lifetime",
        "refresh token lifetime",
        "idle expiration",
        "absolute expiration"
    }
}




# ============================================================
# QUERY EXPANSION
# ============================================================

def build_expanded_query(question: str) -> str:
    """
    Expand the original question with relevant Wiki terminology.

    This helps semantic retrieval find technical content even
    when the user's wording differs from the Wiki wording.
    """

    question_lower = question.lower()

    expansions = []

    # Authentication concepts
    if any(term in question_lower for term in [
        "authentication",
        "authenticate",
        "login",
        "identity",
        "session"
    ]):
        expansions.extend([
            "authentication",
            "identity management",
            "login flow",
            "session management",
            "backend for frontend",
            "BFF"
        ])

    # Token and storage concepts
    if any(term in question_lower for term in [
        "token",
        "store",
        "storage",
        "persist"
    ]):
        expansions.extend([
            "access token",
            "refresh token",
            "ID token",
            "browser storage",
            "server-side Redis",
            "session store",
            "encrypted token bundle",
            "session cookie",
            "localStorage",
            "sessionStorage",
            "IndexedDB"
        ])

    # Cookie security concepts
    if any(term in question_lower for term in [
        "cookie",
        "browser",
        "storage",
        "secure",
        "security"
    ]):
        expansions.extend([
            "HttpOnly",
            "Secure",
            "SameSite",
            "Path=/",
            "Max-Age",
            "__Host-msi_session",
            "host-only cookie",
            "JavaScript inaccessible cookie"
        ])

    # Refresh lifecycle concepts
    if any(term in question_lower for term in [
        "refresh",
        "renew",
        "renewal",
        "rotation",
        "reuse",
        "replay",
        "lifecycle"
    ]):
        expansions.extend([
            "proactive token renewal",
            "pre-expiry refresh",
            "refresh token rotation",
            "single-use refresh token",
            "reuse detection",
            "spent refresh token",
            "token family",
            "family ID",
            "automatic family revocation",
            "replay detection",
            "distributed mutex",
            "Redis concurrency control",
            "grant_type refresh_token",
            "server-side token revocation"
        ])

    # Token lifetime concepts
    if any(term in question_lower for term in [
        "lifetime",
        "expiry",
        "expiration",
        "expire",
        "refresh",
        "token"
    ]):
        expansions.extend([
            "access token lifetime",
            "refresh token lifetime",
            "15 minutes",
            "7 days idle",
            "14 days absolute",
            "120 seconds TTL",
            "token expiration policy"
        ])

    unique_expansions = list(dict.fromkeys(expansions))

    if not unique_expansions:
        return question

    expanded_query = (
        question
        + "\n\nRelevant technical concepts: "
        + ", ".join(unique_expansions)
    )

    return expanded_query


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_term(term: str) -> str:
    """
    Normalize a term for lexical matching.
    """

    term = term.lower().strip()

    term = re.sub(r"[^a-z0-9_-]", "", term)

    return term


def tokenize(text: str) -> list[str]:
    """
    Convert text into normalized tokens.
    """

    words = re.findall(r"[a-zA-Z0-9_-]+", text.lower())

    return [
        normalize_term(word)
        for word in words
        if normalize_term(word)
        and normalize_term(word) not in STOP_WORDS
    ]


# ============================================================
# QUERY TERM WEIGHTS
# ============================================================

def build_query_term_weights(question: str) -> dict:
    """
    Assign additional importance to technical terms
    appearing in the original question.

    Expanded terms receive a smaller contribution.
    """

    original_terms = tokenize(question)

    expanded_query = build_expanded_query(question)

    expanded_terms = tokenize(expanded_query)

    weights = {}

    for term in original_terms:
        weights[term] = weights.get(term, 0) + 1.0

    for term in expanded_terms:
        if term not in weights:
            weights[term] = EXPANSION_WEIGHT

    return weights


# ============================================================
# LEXICAL SCORING
# ============================================================

def calculate_lexical_score(
    question: str,
    chunk_content: str
) -> float:
    """
    Calculate lexical relevance between the question
    and a retrieved chunk.
    """

    query_weights = build_query_term_weights(question)

    if not query_weights:
        return 0.0

    chunk_terms = set(tokenize(chunk_content))

    matched_weight = sum(
        weight
        for term, weight in query_weights.items()
        if term in chunk_terms
    )

    total_weight = sum(query_weights.values())

    if total_weight == 0:
        return 0.0

    return matched_weight / total_weight


# ============================================================
# QUERY EMBEDDING GENERATION
# ============================================================

def generate_query_embedding(question: str) -> list[float]:
    """
    Generate one embedding for the expanded query.

    This is the only Gemini API call made during retrieval.
    """

    expanded_query = build_expanded_query(question)

    response = client.models.embed_content(
        model=MODEL,
        contents=expanded_query,
        config={
            "output_dimensionality": DIMENSIONS
        }
    )

    return response.embeddings[0].values


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:
    """
    Calculate cosine similarity between two vectors.
    """

    dot_product = sum(
        a * b
        for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = sum(
        a * a
        for a in vector_a
    ) ** 0.5

    magnitude_b = sum(
        b * b
        for b in vector_b
    ) ** 0.5

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# ============================================================
# QUERY ASPECT DETECTION
# ============================================================

def detect_query_aspects(question: str) -> list[str]:
    """
    Identify which technical aspects are requested
    by the user's question.
    """

    text = question.lower()

    aspects = []

    storage_triggers = [
        "store",
        "storage",
        "stored",
        "persist"
    ]

    refresh_triggers = [
        "refresh",
        "renew",
        "renewal",
        "rotation",
        "reuse",
        "replay",
        "lifecycle",
        "expiration",
        "expiry"
    ]

    if any(term in text for term in storage_triggers):
        aspects.extend([
            "token_storage",
            "cookie_security"
        ])

    if any(term in text for term in refresh_triggers):
        aspects.extend([
            "proactive_renewal",
            "token_rotation",
            "token_lifetime"
        ])

    return list(dict.fromkeys(aspects))


# ============================================================
# CHUNK ASPECT DETECTION
# ============================================================
 
def detect_chunk_aspects(
    chunk: dict,
    active_aspects: list[str]
) -> list[str]:
    """
    Detect requested aspects using specific technical phrases.

    Generic words are deliberately excluded to reduce
    false-positive aspect matches.
    """

    text = " ".join([
        chunk.get("document_title", ""),
        chunk.get("section_heading", ""),
        chunk.get("content", "")
    ]).lower()

    matched_aspects = []

    for aspect in active_aspects:

        terms = ASPECT_TERMS.get(aspect, set())

        if any(term in text for term in terms):
            matched_aspects.append(aspect)

    return matched_aspects



# ============================================================
# ASPECT-AWARE RESULT SELECTION
# ============================================================

def select_results_with_aspect_coverage(
    results: list[dict],
    top_k: int
) -> list[dict]:
    """
    Select relevant chunks while prioritizing dedicated
    Wiki sections for the requested aspects.

    Phase 1:
        Select the best dedicated Wiki section for each
        requested aspect.

    Phase 2:
        Fill remaining positions using hybrid relevance
        and aspect coverage.

    This function uses existing retrieval results.
    It makes no Gemini API calls.
    """

    preferred_sections = {
        "token_storage": {
            "approved vs. prohibited token storage patterns"
        },

        "cookie_security": {
            "mandatory session cookie attributes"
        },

        "proactive_renewal": {
            "proactive bff renewal & logout revocation"
        },

        "token_rotation": {
            "refresh token rotation & reuse detection"
        },

        "token_lifetime": {
            "standard token lifetimes & cryptography"
        }
    }

    # Sort candidates by hybrid relevance.
    results.sort(
        key=lambda item: item["ranking_score"],
        reverse=True
    )

    selected_results = []
    remaining_results = results.copy()
    covered_aspects = set()

    # Identify all aspects detected in the retrieved candidates.
    active_aspects = set()

    for result in results:
        active_aspects.update(
            result.get("matched_aspects", [])
        )

    # --------------------------------------------------------
    # PHASE 1: SELECT DEDICATED WIKI SECTIONS
    # --------------------------------------------------------

    for aspect, section_names in preferred_sections.items():

        if aspect not in active_aspects:
            continue

        candidates = [
            result
            for result in remaining_results
            if (
                aspect in result.get("matched_aspects", [])
                and result.get(
                    "section_heading", ""
                ).strip().lower() in section_names
            )
        ]

        if not candidates:
            continue

        # Select the most relevant dedicated section.
        best_candidate = max(
            candidates,
            key=lambda item: item["ranking_score"]
        )

        selected_results.append(best_candidate)

        covered_aspects.update(
            best_candidate.get("matched_aspects", [])
        )

        remaining_results.remove(best_candidate)

        if len(selected_results) >= top_k:
            return selected_results[:top_k]

    # --------------------------------------------------------
    # PHASE 2: FILL REMAINING POSITIONS
    # --------------------------------------------------------

    while remaining_results and len(selected_results) < top_k:

        best_result = None
        best_score = float("-inf")

        for candidate in remaining_results:

            candidate_aspects = set(
                candidate.get("matched_aspects", [])
            )

            new_aspects = candidate_aspects - covered_aspects

            selection_score = (
                candidate["ranking_score"]
                + ASPECT_COVERAGE_BONUS * len(new_aspects)
            )

            if selection_score > best_score:
                best_score = selection_score
                best_result = candidate

        if best_result is None:
            break

        selected_results.append(best_result)

        covered_aspects.update(
            best_result.get("matched_aspects", [])
        )

        remaining_results.remove(best_result)

    return selected_results



# ============================================================
# MAIN SEMANTIC + HYBRID SEARCH
# ============================================================

def search_knowledge(
    question: str,
    top_k: int = TOP_K,
    allowed_document_ids=None,
) -> list[dict]:
    """
    Retrieve relevant Wiki chunks using:

    1. Semantic similarity
    2. Lexical relevance
    3. Hybrid ranking
    4. Aspect-aware selection
    """

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {EMBEDDINGS_PATH}"
        )

    with open(
        EMBEDDINGS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    chunks = data["chunks"]
    chunks = filter_chunks_by_document_access(
        chunks,
        allowed_document_ids,
    )

    if not chunks:
        return []

    # --------------------------------------------------------
    # Generate one query embedding
    # --------------------------------------------------------

    query_vector = generate_query_embedding(question)

    # --------------------------------------------------------
    # Detect requested aspects locally
    # --------------------------------------------------------

    active_aspects = detect_query_aspects(question)

    print("\nActive retrieval aspects:", active_aspects)

    # --------------------------------------------------------
    # Calculate semantic and lexical scores
    # --------------------------------------------------------

    results = []

    for chunk in chunks:

        chunk_vector = chunk["embedding"]

        semantic_score = cosine_similarity(
            query_vector,
            chunk_vector
        )

        lexical_score = calculate_lexical_score(
            question,
            chunk.get("content", "")
        )

        ranking_score = (
            SEMANTIC_WEIGHT * semantic_score
            + LEXICAL_WEIGHT * lexical_score
        )

        matched_aspects = detect_chunk_aspects(
            chunk,
            active_aspects
        )

        result = chunk.copy()

        result["similarity_score"] = semantic_score

        result["semantic_similarity_score"] = semantic_score

        result["lexical_score"] = lexical_score

        result["ranking_score"] = ranking_score

        result["matched_aspects"] = matched_aspects

        results.append(result)

    # --------------------------------------------------------
    # Aspect-aware selection
    # --------------------------------------------------------

    selected_results = select_results_with_aspect_coverage(
        results,
        top_k
    )

    # --------------------------------------------------------
    # Retrieval diagnostics
    # --------------------------------------------------------

    print("\n========== RETRIEVAL RESULTS ==========\n")

    for index, result in enumerate(selected_results, start=1):

        print(f"Rank: {index}")

        print("Chunk:", result.get("chunk_id"))

        print(
            "Semantic score:",
            round(result["semantic_similarity_score"], 4)
        )

        print(
            "Lexical score:",
            round(result["lexical_score"], 4)
        )

        print(
            "Hybrid score:",
            round(result["ranking_score"], 4)
        )

        print(
            "Matched aspects:",
            result["matched_aspects"]
        )

        print("-" * 60)

    print("\n=======================================\n")

    return selected_results


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":

    test_question = (
        "Where does our application store authentication tokens "
        "and how does token refresh work?"
    )

    retrieved_chunks = search_knowledge(
        test_question,
        top_k=TOP_K
    )

    print("\nRetrieved chunk count:", len(retrieved_chunks))
