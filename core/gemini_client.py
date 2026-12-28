
import os
import time
import random
import threading

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found.")

MODEL = "gemini-3.1-flash-lite"

# Stay below the configured 15 RPM limit.
MIN_REQUEST_INTERVAL = 4.5

MAX_RETRIES = 4

BASE_RETRY_DELAY = 5
TRANSIENT_RETRIES = 2
TRANSIENT_RETRY_DELAY = 2
TRANSIENT_STATUS_CODES = {408, 500, 502, 503, 504}

REQUEST_TIMEOUT = 120000

_lock = threading.Lock()
_last_request_time = 0.0
_daily_quota_exhausted_models = set()


# =====================================================
# CLIENT
# =====================================================

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(
        timeout=REQUEST_TIMEOUT
    )
)


def is_daily_quota_exhaustion(error):
    """Return whether a 429 describes a daily quota that backoff cannot fix."""

    if getattr(error, "code", None) != 429:
        return False

    details = str(error).lower()
    daily_quota_markers = (
        "requestsperday",
        "requests_per_day",
        "per day limit exceeded",
        "per-day limit exceeded",
    )
    return any(marker in details for marker in daily_quota_markers)


def mark_daily_quota_exhausted(model):
    """Latch a model as unavailable after a confirmed daily quota error."""

    with _lock:
        _daily_quota_exhausted_models.add(model)


def is_model_daily_quota_exhausted(model):
    with _lock:
        return model in _daily_quota_exhausted_models


def is_transient_service_error(error):
    """Identify temporary service or transport failures safe to retry."""

    return (
        isinstance(error, (httpx.TransportError, TimeoutError, ConnectionError))
        or isinstance(error, APIError)
        and error.code in TRANSIENT_STATUS_CODES
    )


# =====================================================
# REQUEST THROTTLING
# =====================================================

def wait_for_request_slot():

    global _last_request_time

    with _lock:

        elapsed = time.monotonic() - _last_request_time

        remaining = MIN_REQUEST_INTERVAL - elapsed

        if remaining > 0:
            time.sleep(remaining)

        _last_request_time = time.monotonic()


# =====================================================
# CENTRALIZED GENERATION
# =====================================================

def generate_content(
    prompt,
    model=MODEL,
    config=None
):
    """
    Centralized Gemini generation with request spacing,
    bounded retries and exponential backoff.
    """

    if is_model_daily_quota_exhausted(model):
        raise RuntimeError(
            f"Gemini daily request quota is already known to be exhausted "
            f"for {model}; skipping the API request for this process."
        )

    transient_retries = 0

    for attempt in range(MAX_RETRIES + 1):

        wait_for_request_slot()

        try:

            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config
            )

            return response

        except (APIError, httpx.TransportError, TimeoutError, ConnectionError) as error:
            if isinstance(error, APIError) and is_daily_quota_exhaustion(error):
                mark_daily_quota_exhausted(model)
                raise RuntimeError(
                    "Gemini daily request quota is exhausted. The request "
                    "was not retried because short backoff cannot restore "
                    "daily quota. Check the AI Studio quota or use a model "
                    "with available quota."
                ) from error

            if attempt == MAX_RETRIES:
                raise

            if isinstance(error, APIError) and error.code == 429:
                delay = BASE_RETRY_DELAY * (2 ** attempt)
                message = "Gemini rate limit reached"
            elif is_transient_service_error(error) and transient_retries < TRANSIENT_RETRIES:
                delay = TRANSIENT_RETRY_DELAY * (2 ** transient_retries)
                transient_retries += 1
                message = "Gemini temporary service error"
            else:
                raise

            delay += random.uniform(0, 1)

            print(
                f"{message}. "
                f"Retrying in {delay:.1f} seconds "
                f"(attempt {attempt + 1}/{MAX_RETRIES})."
            )

            time.sleep(delay)

    raise RuntimeError("Gemini request failed.")
