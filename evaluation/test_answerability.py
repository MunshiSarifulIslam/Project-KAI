from evaluation.evaluate_rag import (
    detects_abstention,
    evaluate_answerability
)


def test_explicit_insufficient_context_is_detected():
    answer = (
        "The provided Wiki context does not contain enough information "
        "to answer this question. It does not include a weather forecast."
    )

    assert detects_abstention(answer)
    assert evaluate_answerability(answer, False)["passed"] is True


def test_missing_information_after_an_answer_is_not_abstention():
    answer = (
        "The access token has a 15-minute hard-cap lifetime. [S1]\n\n"
        "**Missing Information:** The Wiki does not specify the token "
        "refresh response time."
    )

    assert not detects_abstention(answer)
    assert evaluate_answerability(answer, True)["passed"] is True


test_explicit_insufficient_context_is_detected()
test_missing_information_after_an_answer_is_not_abstention()

print("Answerability regression tests passed.")
