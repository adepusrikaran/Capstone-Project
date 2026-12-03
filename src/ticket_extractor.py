
"""Validated ticket extraction with automatic correction retries."""

import json
import re

from src.llm_client import call_llm
from src.prompts import EXTRACTOR_SYSTEM_PROMPT

ALLOWED_CATEGORIES = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}


def validate_ticket(data):
    """Validate the extracted ticket fields."""

    errors = []

    if not isinstance(data, dict):
        return ["Response must be a JSON object."]

    required_fields = {
        "subscriber_id",
        "category",
        "urgency",
        "wants_refund"
    }

    if set(data.keys()) != required_fields:
        errors.append("Response must contain exactly the four required fields.")

    subscriber_id = data.get("subscriber_id")

    if subscriber_id is not None:
        if not isinstance(subscriber_id, str) or not re.fullmatch(
            r"TP\d{5}", subscriber_id
        ):
            errors.append("subscriber_id must be TP followed by five digits or null.")

    if data.get("category") not in ALLOWED_CATEGORIES:
        errors.append("category must be billing, signal, plan_change, or cancellation.")

    urgency = data.get("urgency")

    if isinstance(urgency, bool) or not isinstance(urgency, int) or not 1 <= urgency <= 5:
        errors.append("urgency must be an integer between 1 and 5.")

    if not isinstance(data.get("wants_refund"), bool):
        errors.append("wants_refund must be true or false.")

    return errors


def extract_ticket(ticket, max_attempts=3):
    """Extract ticket fields and retry when validation fails."""

    messages = [
        {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
        {"role": "user", "content": ticket}
    ]

    for attempt in range(max_attempts):
        response = call_llm(messages)

        try:
            extracted = json.loads(response)
            errors = validate_ticket(extracted)
        except json.JSONDecodeError:
            errors = ["Response is not valid JSON."]
            extracted = None

        if not errors:
            return extracted

        if attempt == max_attempts - 1:
            raise ValueError(
                f"Ticket extraction failed after {max_attempts} attempts: {errors}"
            )

        validation_message = (
            "VALIDATION ERROR: " + " ".join(errors) +
            " Please correct the response and return valid JSON only."
        )

        messages.append({
            "role": "assistant",
            "content": response
        })

        messages.append({
            "role": "user",
            "content": validation_message
        })

    raise ValueError("Ticket extraction failed.")
