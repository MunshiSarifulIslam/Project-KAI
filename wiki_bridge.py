"""One local Wiki question per process. Reserve stdout for the JSON response."""
import json
import sys
from contextlib import redirect_stdout


def public_answer(result):
    from generation.answer_quality import segment_source_ids

    cited = set(segment_source_ids(result["answer"]))
    return {
        "answer": result["answer"],
        "status": result.get("grounding", {}).get("status", "not_required"),
        "sources": [
            {key: source.get(key) for key in (
                "source_id", "document_id", "section_id", "section_heading", "document_title"
            )}
            for source in result["sources"] if source["source_id"] in cited
        ],
    }


if __name__ == "__main__":
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        from main import run_kai
        response = public_answer(run_kai(request["question"], request.get("history", [])[-3:]))
    print(json.dumps(response))
