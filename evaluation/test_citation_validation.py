from evaluation.evaluate_rag import evaluate_citations


def test_grouped_citations_validate_each_source_id():
    result = evaluate_citations(
        "Token storage is server-side [S3, S4].",
        [
            {"source_id": "S3"},
            {"source_id": "S4"},
        ],
        require_citation=True,
    )

    assert result["used"] == ["S3", "S4"]
    assert result["valid"] == ["S3", "S4"]
    assert result["invalid"] == []
    assert result["passed"]


def test_grouped_citations_report_invalid_source_ids():
    result = evaluate_citations(
        "Token storage is server-side [S3, S99].",
        [{"source_id": "S3"}],
        require_citation=True,
    )

    assert result["used"] == ["S3", "S99"]
    assert result["valid"] == ["S3"]
    assert result["invalid"] == ["S99"]
    assert not result["passed"]


test_grouped_citations_validate_each_source_id()
test_grouped_citations_report_invalid_source_ids()
print("Citation validation tests passed.")
