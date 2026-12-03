
"""Reliable offline and configurable live chat API client."""

import os
import time
import warnings
import requests
import mock_llm

BASE_DELAY = 0.05
MODEL_NAME = "openai/gpt-4o-mini"
REAL_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages, handle rate limits, and return assistant text."""

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        url = REAL_URL
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        post_request = requests.post

    else:
        url = mock_llm.URL
        api_key = os.getenv("LLM_API_KEY", "offline-mock-token")
        post_request = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for retry_number in range(4):
        if mode == "live":
            response = post_request(
                url,
                headers=headers,
                json=payload,
                timeout=60
            )
        else:
            response = post_request(
                url,
                headers=headers,
                json=payload
            )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "Response was truncated because max_tokens was reached."
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number < 3:
                delay = BASE_DELAY * (2 ** retry_number)
                time.sleep(delay)
                continue

            raise RuntimeError(
                "Rate limit error: maximum of 3 retries exceeded."
            )

        raise RuntimeError(
            f"LLM API error: HTTP {response.status_code} - {response.text}"
        )

    raise RuntimeError("LLM request failed after retries.")
