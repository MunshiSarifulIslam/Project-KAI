# End-to-end RAG reliability evaluation

The full 16-case live evaluation used expanded BM25, top-k 7, and
`gemini-3.1-flash-lite` for both generation and semantic judging. Semantic
grounding was enabled.

## Full run

| Outcome | Cases |
| --- | ---: |
| Passed | 12 |
| Failed | 3 |
| Blocked | 1 |

The pass rate among completed cases was 80% (12/15). RAG-002, RAG-008,
and RAG-014 failed semantic grounding. RAG-012 was blocked by a judge
service error. Blocked cases are excluded from the pass rate.

The full run preceded the latest prompt changes for exclusivity,
requirement strength, and explicit conditional wording. Its results are
therefore a provisional baseline for the earlier prompt. The local JSON
report is `evaluation/rag-full-reliability-report.json`.

## Focused recheck

After the prompt changes, RAG-002, RAG-008, RAG-012, and RAG-014 all
passed (4/4), with no blocked cases. The local report is
`evaluation/rag-grounding-recheck-report.json`. A fresh full-suite run is
still needed to verify the updated prompt across all 16 cases.

## Reproduce

```bash
python -m evaluation.evaluate_rag --report evaluation/rag-full-reliability-report.json
python -m evaluation.evaluate_rag --case RAG-002,RAG-008,RAG-012,RAG-014 --report evaluation/rag-grounding-recheck-report.json
```

Live evaluation requires Gemini access and consumes request quota. JSON
reports are ignored by Git and remain local unless explicitly added.
