from generation.answer_generator import build_source_metadata
from wiki_bridge import public_answer


def test_cited_sections_only():
    sources = build_source_metadata([
        {"document_id": "a", "section_id": "intro", "content": "private excerpt"},
        {"document_id": "b", "section_id": "limits", "embedding": [1]},
    ])
    result = public_answer({
        "answer": "15 minutes [S2].", "grounding": {"status": "verified"},
        "sources": sources, "query_analysis": {"reason": "internal"},
    })
    assert result["status"] == "verified"
    assert len(result["sources"]) == 1
    source = result["sources"][0]
    assert source["document_id"] == "b" and source["section_id"] == "limits"
    assert "content" not in source and "embedding" not in source
    assert "query_analysis" not in result
    assert public_answer({"answer": "No evidence.", "sources": sources})["sources"] == []


if __name__ == "__main__":
    test_cited_sections_only()
    print("Wiki bridge tests passed.")
