
import json
import math
import re
from collections import Counter
from pathlib import Path
from core.access_control import filter_chunks_by_document_access


# ============================================================
# CONFIGURATION
# ============================================================

BM25_K1 = 1.5
BM25_B = 0.75
TOP_K = 7

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMBEDDINGS_FILE = PROJECT_ROOT / "knowledge_base" / "embeddings.json"


# ============================================================
# STOP WORDS
# ============================================================

STOP_WORDS = {
    "a", "an", "the",
    "is", "are", "was", "were",
    "be", "been", "being",
    "and", "or", "but",
    "of", "in", "on", "at",
    "to", "for", "from",
    "with", "by", "as",
    "it", "its",
    "this", "that", "these", "those",
    "what", "which", "who", "whom",
    "how", "when", "where", "why",
    "does", "do", "did",
    "can", "could", "should", "would",
    "will", "shall",
    "has", "have", "had",
    "not", "no",
    "into", "about", "across",
    "their", "there", "they",
    "we", "our", "you", "your",
    "i", "me", "my",
    "application",
}


# ============================================================
# DOMAIN TERMINOLOGY EXPANSION
# ============================================================

QUERY_SYNONYMS = {
    "resilience": [
        "retry",
        "retries",
        "circuit",
        "breaker",
        "deadline",
        "timeout",
        "backoff",
        "failover",
    ],
    "mechanisms": [
        "retry",
        "circuit",
        "breaker",
        "timeout",
        "backoff",
    ],
    "communication": [
        "grpc",
        "events",
        "messaging",
        "service-to-service",
    ],
    "canary": [
        "progressive",
        "stages",
        "traffic",
        "deployment",
        "release",
    ],
    "rollout": [
        "deployment",
        "release",
        "progressive",
        "canary",
        "rollback",
    ],
    "authentication": [
        "session",
        "cookie",
        "bff",
        "token",
    ],
    "tokens": [
        "session",
        "cookie",
        "storage",
        "bff",
    ],
    "store": [
        "storage",
        "session",
        "cookie",
    ],
}


def expand_query_tokens(query_tokens: list[str]) -> list[str]:
    """
    Expand query tokens using known engineering terminology.

    Original query tokens are retained.
    Related technical terms are added for retrieval.

    This does not modify the BM25 scoring formula.
    """

    expanded_tokens = list(query_tokens)

    for token in query_tokens:
        synonyms = QUERY_SYNONYMS.get(token, [])
        expanded_tokens.extend(synonyms)

    return expanded_tokens


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase tokens and remove stop words.
    """

    tokens = re.findall(r"[a-zA-Z0-9_-]+", text.lower())

    return [
        token
        for token in tokens
        if token not in STOP_WORDS
    ]


# ============================================================
# BM25 IMPLEMENTATION
# ============================================================

class BM25:

    def __init__(
        self,
        documents: list[list[str]],
        k1: float = BM25_K1,
        b: float = BM25_B,
    ):
        self.documents = documents
        self.k1 = k1
        self.b = b

        self.document_count = len(documents)

        self.document_lengths = [
            len(document)
            for document in documents
        ]

        self.average_document_length = (
            sum(self.document_lengths) / self.document_count
            if self.document_count > 0
            else 0
        )

        self.document_frequencies = Counter()

        for document in documents:
            unique_terms = set(document)

            for term in unique_terms:
                self.document_frequencies[term] += 1

        self.idf = {}

        for term, frequency in self.document_frequencies.items():

            self.idf[term] = math.log(
                1
                + (
                    self.document_count - frequency + 0.5
                ) / (
                    frequency + 0.5
                )
            )

        self.term_frequencies = [
            Counter(document)
            for document in documents
        ]

    def score(
        self,
        query_tokens: list[str],
        document_index: int,
    ) -> float:
        """
        Calculate BM25 relevance score for one document.
        """

        document_length = self.document_lengths[document_index]

        term_frequency = self.term_frequencies[document_index]

        score = 0.0

        for term in query_tokens:

            if term not in term_frequency:
                continue

            tf = term_frequency[term]
            idf = self.idf.get(term, 0.0)

            numerator = tf * (self.k1 + 1)

            denominator = tf + self.k1 * (
                1 - self.b
                + self.b * (
                    document_length / self.average_document_length
                )
            )

            score += idf * (numerator / denominator)

        return score


# ============================================================
# BM25 CHUNK RANKING
# ============================================================

def rank_chunks_bm25(
    question: str,
    chunks: list[dict],
    top_k: int = TOP_K,
    use_query_expansion: bool = True,
    allowed_document_ids=None,
) -> list[dict]:
    """
    Rank knowledge-base chunks using BM25.

    Args:
        question:
            User's query.

        chunks:
            List of knowledge-base chunks.

        top_k:
            Number of top results to return.

        use_query_expansion:
            Enable or disable domain terminology expansion.

            False = Original BM25
            True  = Expanded BM25

    Returns:
        Ranked list of chunks with BM25 scores.
    """

    chunks = filter_chunks_by_document_access(
        chunks,
        allowed_document_ids,
    )

    if not chunks:
        return []

    # Tokenize original query
    query_tokens = tokenize(question)

    # Optional domain terminology expansion
    if use_query_expansion:
        query_tokens = expand_query_tokens(query_tokens)

    if not query_tokens:
        return []

    documents = []

    for chunk in chunks:

        document_text = " ".join([
            chunk.get("document_title", ""),
            chunk.get("section_heading", ""),
            chunk.get("content", ""),
        ])

        document_tokens = tokenize(document_text)

        documents.append(document_tokens)

    # Build BM25 index
    bm25 = BM25(documents)

    # Calculate relevance scores
    ranked_results = []

    for index, chunk in enumerate(chunks):

        score = bm25.score(
            query_tokens=query_tokens,
            document_index=index,
        )

        result = chunk.copy()
        result["bm25_score"] = score

        ranked_results.append(result)

    # Sort by descending BM25 score
    ranked_results.sort(
        key=lambda item: item["bm25_score"],
        reverse=True,
    )

    return ranked_results[:top_k]


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

def load_chunks() -> list[dict]:
    """
    Load chunks from the existing embeddings JSON file.
    """

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            f"Knowledge-base file not found: {EMBEDDINGS_FILE}"
        )

    with open(
        EMBEDDINGS_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    # Support the existing knowledge-base structure
    if isinstance(data, dict):
        chunks = data.get("chunks", [])
    elif isinstance(data, list):
        chunks = data
    else:
        raise ValueError(
            "Unsupported embeddings.json structure."
        )

    if not chunks:
        raise ValueError(
            "No chunks found in the knowledge base."
        )

    return chunks


# ============================================================
# SEARCH FUNCTION
# ============================================================

def search_bm25(
    question: str,
    top_k: int = TOP_K,
    use_query_expansion: bool = False,
    allowed_document_ids=None,
) -> list[dict]:
    """
    Load knowledge-base chunks and perform BM25 search.
    """

    chunks = load_chunks()

    return rank_chunks_bm25(
        question=question,
        chunks=chunks,
        top_k=top_k,
        use_query_expansion=use_query_expansion,
        allowed_document_ids=allowed_document_ids,
    )


# ============================================================
# MANUAL TESTING
# ============================================================

if __name__ == "__main__":

    test_question = (
        "What resilience mechanisms are defined "
        "for inter-service communication?"
    )

    print("\nOriginal BM25")
    print("=" * 70)

    original_results = search_bm25(
        question=test_question,
        top_k=TOP_K,
        use_query_expansion=False,
    )

    for rank, chunk in enumerate(original_results, start=1):

        print(
            f"\nRank: {rank}"
            f"\nScore: {chunk['bm25_score']:.4f}"
            f"\nDocument: {chunk.get('document_title')}"
            f"\nSection: {chunk.get('section_heading')}"
            f"\nChunk ID: {chunk.get('chunk_id')}"
        )

    print("\n\nExpanded BM25")
    print("=" * 70)

    expanded_results = search_bm25(
        question=test_question,
        top_k=TOP_K,
        use_query_expansion=True,
    )

    for rank, chunk in enumerate(expanded_results, start=1):

        print(
            f"\nRank: {rank}"
            f"\nScore: {chunk['bm25_score']:.4f}"
            f"\nDocument: {chunk.get('document_title')}"
            f"\nSection: {chunk.get('section_heading')}"
            f"\nChunk ID: {chunk.get('chunk_id')}"
        )

# ============================================================
# PRODUCTION RETRIEVAL ENTRY POINT
# ============================================================

def search_knowledge_bm25(
    question: str,
    top_k: int = TOP_K,
    allowed_document_ids=None,
) -> list[dict]:
    """
    Production entry point for expanded BM25 retrieval.

    Uses the existing knowledge base and returns the same
    chunk structure expected by downstream RAG components.
    """

    return search_bm25(
        question=question,
        top_k=top_k,
        use_query_expansion=True,
        allowed_document_ids=allowed_document_ids,
    )
