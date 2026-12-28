"""Check follow-up resolution without calling Gemini."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import main


def test_context_stays_in_query_analysis():
    question = "When is it refreshed?"
    history = [{"question": "Where is the token?", "answer": "Old response [S7]."}]
    resolved = "When is the access token refreshed?"
    analysis = dict(intent="refresh", requires_wiki=True, can_answer_without_wiki=False,
                    search_queries=["token renewal"], reason="Wiki policy",
                    standalone_question=resolved)
    with (
        patch.object(main, "generate_content",
                     return_value=SimpleNamespace(text=json.dumps(analysis))) as analyze,
        patch.object(main, "generate_answer", return_value={"answer": "Fresh", "sources": []}) as generate,
    ):
        result = main._run_kai(question, history)
        assert analyze.call_args.kwargs["model"] == main.QUERY_ANALYSIS_MODEL
        assert result["question"] == question
        assert json.loads(analyze.call_args.kwargs["prompt"])["history"] == history
        assert generate.call_args.kwargs["question"] == resolved
        assert "Old response" not in str(generate.call_args)
        main._run_kai("A new topic?")
        assert generate.call_args.kwargs["question"] == "A new topic?"


if __name__ == "__main__":
    test_context_stays_in_query_analysis()
    print("Conversation tests passed.")
