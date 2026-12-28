from core.runtime_config import load_retrieval_settings


def test_defaults_keep_expanded_bm25_and_top_seven():
    settings = load_retrieval_settings({})
    assert settings.strategy == "bm25_expanded"
    assert settings.top_k == 7


def test_environment_can_select_supported_strategy_and_top_k():
    settings = load_retrieval_settings({
        "KAI_RETRIEVAL_STRATEGY": " semantic ",
        "KAI_TOP_K": "5",
    })
    assert settings.strategy == "semantic"
    assert settings.top_k == 5


def test_unknown_strategy_is_rejected():
    try:
        load_retrieval_settings({"KAI_RETRIEVAL_STRATEGY": "unknown"})
    except ValueError as error:
        assert "KAI_RETRIEVAL_STRATEGY" in str(error)
    else:
        raise AssertionError("Expected an unknown strategy to be rejected")


def test_rrf_can_be_selected_explicitly():
    settings = load_retrieval_settings({"KAI_RETRIEVAL_STRATEGY": "bm25_rrf"})
    assert settings.strategy == "bm25_rrf"


def test_invalid_top_k_values_are_rejected():
    for value in ("0", "-2", "seven"):
        try:
            load_retrieval_settings({"KAI_TOP_K": value})
        except ValueError as error:
            assert "KAI_TOP_K" in str(error)
        else:
            raise AssertionError(f"Expected KAI_TOP_K={value!r} to be rejected")


test_defaults_keep_expanded_bm25_and_top_seven()
test_environment_can_select_supported_strategy_and_top_k()
test_unknown_strategy_is_rejected()
test_rrf_can_be_selected_explicitly()
test_invalid_top_k_values_are_rejected()
print("Runtime configuration tests passed.")
