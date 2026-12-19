
import json
import math
import re
from collections import Counter
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BM25_K1 = 1.5
BM25_B = 0.75
TOP_K = 7

EMBEDDINGS_PATH = (
    Path(__file__).resolve().parent.parent
    / "knowledge_base"
    / "embeddings.json"
)


# ============================================================
# TEXT PREPROCESSING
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


def tokenize(text: str) -> list[str]:
    """Normalize text into tokens for BM25."""

    words = re.findall(r"[a-zA-Z0-9_-]+", text.lower())

    return [
        word
        for word in words
        if word not in STOP_WORDS
    ]


# ============================================================
# BM25 IMPLEMENTATION
# ============================================================

class BM25:

    def __init__(
        self,
        corpus: list[list[str]],
        k1: float = BM25_K1,
        b: float = BM25_B
    ):
        self.corpus = corpus
        self.k1 = k1
        self.b = b

        self.document_count = len(corpus)

        self.document_lengths = [
            len(document)
            for document in corpus
        ]

        self.average_document_length = (
            sum(self.document_lengths) / self.document_count
            if self.document_count else 0
        )

        self.document_frequencies = Counter()

        for document in corpus:
            unique_terms = set(document)

            for term in unique_terms:
                self.document_frequencies[term] += 1

        self.idf = {}

        for term, frequency in self.document_frequencies.items():

            self.idf[term] = math.log(
                1 + (
                    self.document_count - frequency + 0.5
                ) / (
                    frequency + 0.5
                )
            )

        self.term_frequencies = [
            Counter(document)
            for document in corpus
        ]

    def get_scores(self, query: list[str]) -> list[float]:
        """Calculate BM25 score for every document."""

        scores = []

        for index, term_counts in enumerate(self.term_frequencies):

            document_length = self.document_lengths[index]

            score = 0.0

            for term in query:

                if term not in term_counts:
                    continue

                frequency = term_counts[term]
                inverse_document_frequency = self.idf.get(term, 0)

                length_normalization = (
                    self.k1 * (
                        1 - self.b
                        + self.b * (
                            document_length
                            / self.average_document_length
                        )
                    )
                ) if self.average_document_length else 0

                term_score = (
                    inverse_document_frequency
                    * frequency
                    * (self.k1 + 1)
                    / (frequency + length_normalization)
                )

                score += term_score

            scores.append(score)

        return scores


# ============================================================
# BM25 RETRIEVAL
# ============================================================

def rank_chunks_bm25(
    question: str,
    chunks: list[dict],
    top_k: int = TOP_K
) -> list[dict]:
    """
    Rank Wiki chunks using BM25 only.

    No embeddings, semantic similarity, query expansion,
    or aspect-aware selection are applied.
    """

    if not chunks:
        return []

    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    corpus = []

    for chunk in chunks:

        searchable_text = " ".join([
            chunk.get("document_title", ""),
            chunk.get("section_heading", ""),
            chunk.get("content", "")
        ])

        corpus.append(tokenize(searchable_text))

    bm25 = BM25(corpus)

    scores = bm25.get_scores(query_tokens)

    results = []

    for chunk, score in zip(chunks, scores):

        result = chunk.copy()
        result["bm25_score"] = score

        results.append(result)

    results.sort(
        key=lambda item: item["bm25_score"],
        reverse=True
    )

    return results[:top_k]


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

def search_bm25(
    question: str,
    top_k: int = TOP_K
) -> list[dict]:
    """Load Wiki chunks and perform BM25 retrieval."""

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"Knowledge base not found: {EMBEDDINGS_PATH}"
        )

    with open(
        EMBEDDINGS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    chunks = data["chunks"]

    return rank_chunks_bm25(
        question=question,
        chunks=chunks,
        top_k=top_k
    )


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":

    test_question = (
        "Where does our application store authentication tokens "
        "and how does token refresh work?"
    )

    results = search_bm25(
        test_question,
        top_k=TOP_K
    )

    print("\n========== BM25 RETRIEVAL RESULTS ==========\n")

    for rank, result in enumerate(results, start=1):

        print(f"Rank: {rank}")
        print("Chunk:", result.get("chunk_id"))
        print("Document:", result.get("document_title"))
        print("Section:", result.get("section_heading"))
        print("BM25 Score:", round(result["bm25_score"], 4))
        print("-" * 60)

    print("\nTotal retrieved:", len(results))
