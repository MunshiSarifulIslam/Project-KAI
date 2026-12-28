"""Validated runtime configuration for the KAI application."""

from dataclasses import dataclass
import os


SUPPORTED_RETRIEVAL_STRATEGIES = {
    "semantic",
    "bm25",
    "bm25_expanded",
    "bm25_rrf",
}


@dataclass(frozen=True)
class RetrievalSettings:
    strategy: str
    top_k: int


def load_retrieval_settings(environ=None) -> RetrievalSettings:
    """Load and validate retrieval settings from environment variables."""

    env = os.environ if environ is None else environ
    strategy = env.get(
        "KAI_RETRIEVAL_STRATEGY",
        "bm25_expanded",
    ).strip().lower()

    if strategy not in SUPPORTED_RETRIEVAL_STRATEGIES:
        supported = ", ".join(sorted(SUPPORTED_RETRIEVAL_STRATEGIES))
        raise ValueError(
            f"KAI_RETRIEVAL_STRATEGY must be one of: {supported}. "
            f"Received: {strategy or '<empty>'}."
        )

    raw_top_k = env.get("KAI_TOP_K", "7").strip()

    try:
        top_k = int(raw_top_k)
    except ValueError as error:
        raise ValueError(
            f"KAI_TOP_K must be a positive integer. Received: {raw_top_k!r}."
        ) from error

    if top_k < 1:
        raise ValueError(
            f"KAI_TOP_K must be a positive integer. Received: {top_k}."
        )

    return RetrievalSettings(strategy=strategy, top_k=top_k)
