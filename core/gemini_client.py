
import os
import time
import random
import threading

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

MODEL = "gemini-3.5-flash-lite"

# Stay below the configured 15 RPM limit.
MIN_REQUEST_INTERVAL = 4.5

MAX_RETRIES = 4

BASE_RETRY_DELAY = 5

REQUEST_TIMEOUT = 120000

_lock = threading.Lock()
_last_request_time = 0.0


# =====================================================
# CLIENT
# =====================================================

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(
        timeout=REQUEST_TIMEOUT
    )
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

    for attempt in range(MAX_RETRIES + 1):

        wait_for_request_slot()

        try:

            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config
            )

            return response

        except APIError as error:

            if error.code != 429:
                raise

            if attempt == MAX_RETRIES:
                raise

            delay = BASE_RETRY_DELAY * (2 ** attempt)

            delay += random.uniform(0, 1)

            print(
                f"Gemini rate limit reached. "
                f"Retrying in {delay:.1f} seconds "
                f"(attempt {attempt + 1}/{MAX_RETRIES})."
            )

            time.sleep(delay)

    raise RuntimeError("Gemini request failed.")
