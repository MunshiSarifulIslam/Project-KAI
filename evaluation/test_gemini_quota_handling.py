from core.gemini_client import (
    is_daily_quota_exhaustion,
    is_model_daily_quota_exhausted,
    mark_daily_quota_exhausted,
)


def test_daily_quota_is_not_retryable():
    class QuotaError:
        code = 429

        def __str__(self):
            return (
                "GenerateRequestsPerDayPerProject-FreeTier quota exceeded"
            )

    assert is_daily_quota_exhaustion(QuotaError())


def test_short_rate_limit_is_retryable():
    class RateLimitError:
        code = 429

        def __str__(self):
            return "RequestsPerMinutePerProject quota exceeded"

    assert not is_daily_quota_exhaustion(RateLimitError())


def test_non_429_errors_are_not_daily_quota_errors():
    class ServerError:
        code = 503

        def __str__(self):
            return "GenerateRequestsPerDayPerProject quota exceeded"

    assert not is_daily_quota_exhaustion(ServerError())


def test_quota_latch_is_scoped_to_model():
    exhausted_model = "test-model-daily-quota"
    other_model = "test-model-with-quota"

    assert not is_model_daily_quota_exhausted(exhausted_model)
    assert not is_model_daily_quota_exhausted(other_model)

    mark_daily_quota_exhausted(exhausted_model)

    assert is_model_daily_quota_exhausted(exhausted_model)
    assert not is_model_daily_quota_exhausted(other_model)


test_daily_quota_is_not_retryable()
test_short_rate_limit_is_retryable()
test_non_429_errors_are_not_daily_quota_errors()
test_quota_latch_is_scoped_to_model()
print("Gemini quota handling tests passed.")
