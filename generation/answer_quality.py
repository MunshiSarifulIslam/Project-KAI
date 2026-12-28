"""Local checks for citation placement in generated answers."""

import re


CITATION = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
LIST_PREFIX = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)")
BOLD_HEADING = re.compile(r"^\*\*[^*\n]+\*\*\s*:?$")
ABSTENTION = (
    "The provided Wiki context does not contain enough information "
    "to answer this question."
)
UNAVAILABLE = (
    "I could not verify the answer against the available Wiki sources. "
    "Please try again."
)
PARTIAL_NOTICE = (
    "The provided Wiki context does not contain enough information "
    "to answer the remaining part of the question."
)


def answer_segments(answer):
    """Return the text segments used for citation and evidence checks."""
    if (answer or "").strip() in {ABSTENTION, UNAVAILABLE}:
        return []
    segments = []
    in_fence = False
    lines = (answer or "").splitlines()

    for index, raw in enumerate(lines):
        line = raw.strip()
        if line.startswith("```") or line.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence or not line or re.match(r"^#{1,6}\s", line):
            continue
        line = LIST_PREFIX.sub("", line).strip()
        if not line or not re.search(r"\w", CITATION.sub("", line)):
            continue
        next_line = next((s.strip() for s in lines[index + 1:] if s.strip()), "")
        if "|" in line and re.fullmatch(r"[\s|:\-]+", next_line):
            continue
        # A standalone label or list introduction contains no claim itself.
        if BOLD_HEADING.fullmatch(line):
            continue
        plain = re.sub(r"[*_~`]", "", line).strip()
        if (
            plain.endswith(":") and not CITATION.search(line)
            and (
                len(plain.split()) <= 8 or LIST_PREFIX.match(next_line)
                or re.match(r"^#{1,6}\s", next_line)
                or BOLD_HEADING.fullmatch(next_line)
            )
        ):
            continue

        # Models commonly put citations after sentence punctuation.
        line = re.sub(
            r"([.!?])[ \t]*(\[S\d+(?:\s*,\s*S\d+)*\](?:[ \t]*\[S\d+(?:\s*,\s*S\d+)*\])*)",
            lambda match: f" {match.group(2).strip()}{match.group(1)}",
            line,
        )
        for segment in re.split(r"(?<=[.!?])\s+(?=\S)", line):
            if not re.search(r"\w", CITATION.sub("", segment)):
                continue
            if segment.startswith(
                "The provided Wiki context does not contain enough information"
            ):
                continue
            segments.append(segment.strip())
    return segments


def segment_source_ids(segment):
    return list(dict.fromkeys(
        source_id for group in CITATION.findall(segment)
        for source_id in re.findall(r"S\d+", group)
    ))


def remove_uncited_lead(answer):
    """Drop an uncited introduction before a cited section or list."""
    lines = (answer or "").splitlines()
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is None:
        return answer
    lead = lines[first].strip()
    following = next((line.strip() for line in lines[first + 1:] if line.strip()), "")
    if (
        lead.endswith(".") and not re.search(r"(?<=[.!?])\s+\S", lead)
        and not segment_source_ids(lead)
        and not re.match(r"^#{1,6}\s", lead) and not LIST_PREFIX.match(lead)
        and (re.match(r"^#{1,6}\s", following)
             or LIST_PREFIX.match(following) or BOLD_HEADING.fullmatch(following))
    ):
        remainder = "\n".join(lines[first + 1:]).strip()
        if any(segment_source_ids(segment) for segment in answer_segments(remainder)):
            return remainder
    return answer


def check_citation_coverage(answer, sources):
    """Check citation presence per text segment, without judging factual support."""
    available = {source.get("source_id") for source in sources}
    used = set(segment_source_ids(answer or ""))
    segments = answer_segments(answer)
    uncited = [segment for segment in segments if not segment_source_ids(segment)]
    cited_segments = len(segments) - len(uncited)

    invalid = sorted(used - available)
    return {
        "segments_checked": len(segments),
        "cited_segments": cited_segments,
        "uncited_segments": uncited,
        "invalid_source_ids": invalid,
        "passed": not uncited and not invalid,
    }
