from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from google.genai.errors import APIError

from core import gemini_client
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


def api_error(code, message):
    return APIError(code, {"error": {"code": code, "message": message}})


def test_transient_service_errors_are_retried():
    request = Mock(side_effect=[
        api_error(503, "Unavailable"),
        api_error(504, "Deadline exceeded"),
        "response",
    ])
    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=request))

    with (
        patch.object(gemini_client, "client", fake_client),
        patch.object(gemini_client, "wait_for_request_slot"),
        patch.object(gemini_client.time, "sleep") as sleep,
    ):
        assert gemini_client.generate_content("question") == "response"

    assert request.call_count == 3
    assert sleep.call_count == 2


def test_transport_errors_stop_after_bounded_retries():
    request = Mock(side_effect=httpx.ReadTimeout("read timed out"))
    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=request))

    with (
        patch.object(gemini_client, "client", fake_client),
        patch.object(gemini_client, "wait_for_request_slot"),
        patch.object(gemini_client.time, "sleep"),
    ):
        try:
            gemini_client.generate_content("question")
        except httpx.ReadTimeout:
            pass
        else:
            raise AssertionError("Expected the timeout to propagate")

    assert request.call_count == gemini_client.TRANSIENT_RETRIES + 1


def test_invalid_request_is_not_retried():
    request = Mock(side_effect=api_error(400, "Invalid request"))
    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=request))

    with (
        patch.object(gemini_client, "client", fake_client),
        patch.object(gemini_client, "wait_for_request_slot"),
        patch.object(gemini_client.time, "sleep") as sleep,
    ):
        try:
            gemini_client.generate_content("question")
        except APIError:
            pass
        else:
            raise AssertionError("Expected the API error to propagate")

    assert request.call_count == 1
    sleep.assert_not_called()


def test_daily_quota_error_stops_requests_for_that_model():
    model = "test-model-daily-quota-request"
    request = Mock(side_effect=api_error(
        429, "GenerateRequestsPerDayPerProject-FreeTier quota exceeded"
    ))
    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=request))

    with (
        patch.object(gemini_client, "client", fake_client),
        patch.object(gemini_client, "wait_for_request_slot"),
        patch.object(gemini_client.time, "sleep") as sleep,
    ):
        for _ in range(2):
            try:
                gemini_client.generate_content("question", model=model)
            except RuntimeError as error:
                assert "daily request quota" in str(error)
            else:
                raise AssertionError("Expected daily quota exhaustion")

    assert request.call_count == 1
    sleep.assert_not_called()

test_daily_quota_is_not_retryable()
test_short_rate_limit_is_retryable()
test_non_429_errors_are_not_daily_quota_errors()
test_quota_latch_is_scoped_to_model()
test_transient_service_errors_are_retried()
test_transport_errors_stop_after_bounded_retries()
test_invalid_request_is_not_retried()
test_daily_quota_error_stops_requests_for_that_model()
print("Gemini quota handling tests passed.")
