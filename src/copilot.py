
import sys
import json
import sqlite3
import warnings

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import joblib

from pydantic import BaseModel, ValidationError


ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import build_feature_table
from src.policy_rag import retrieve_policy
from src.llm_client import call_llm


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


SYSTEM_PROMPT = """
RETENTION BRIEF

You are a professional subscriber retention analyst.

Return exactly one valid JSON object.
Use only the supplied policy context.
Do not invent offers or policy rules.
Follow the retention policy rules exactly.

Required JSON fields:
subscriber_id
risk_band
recommended_action
policy_source

Do not include Markdown or explanations.
"""


def get_expected_action(risk_band, tenure_months, failed_recharges):
    if risk_band == "High" and failed_recharges >= 3:
        return (
            "Offer an auto-renew setup call and a 7 day grace extension."
        )

    elif risk_band == "High" and tenure_months >= 12:
        return (
            "Offer a loyalty discount of 15 percent on the next three recharges."
        )

    elif risk_band == "High":
        return "Offer a free add-on pack for 2 months."

    return "No retention offer applies; keep monitoring the account."


def build_brief(subscriber_id):

    # 1. Read subscriber and recharge data from SQLite
    conn = sqlite3.connect(ROOT / "data" / "tataplay.db")

    try:
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers", conn
        )

        recharges = pd.read_sql_query(
            "SELECT * FROM recharges", conn
        )

        tenure_result = pd.read_sql_query(
            "SELECT tenure_months FROM subscribers WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,)
        )
    finally:
        conn.close()

    if tenure_result.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    tenure_months = int(tenure_result.iloc[0]["tenure_months"])

    # 2. Build features using the shared Part B function
    modeling_table = build_feature_table(
        subscribers,
        recharges
    )

    subscriber_row = modeling_table[
        modeling_table["subscriber_id"] == subscriber_id
    ].copy()

    if subscriber_row.empty:
        raise ValueError(f"No feature row for {subscriber_id}")

    n_failed = int(subscriber_row.iloc[0]["n_failed_6m"])

    # 3. Load saved model and re-score subscriber
    model = joblib.load(
        ROOT / "outputs" / "churn_model.joblib"
    )

    feature_columns = list(model.feature_names_in_)

    X_subscriber = subscriber_row[feature_columns].copy()

    # Convert SQLite None values to NaN before prediction
    X_subscriber = X_subscriber.replace({None: np.nan})

    classes = list(model.classes_)
    positive_index = classes.index(1)

    churn_probability = float(
        model.predict_proba(X_subscriber)[0][positive_index]
    )

    # 4. Compare with Part B priority CSV
    priority = pd.read_csv(
        ROOT / "outputs" / "retention_priority.csv"
    )

    priority_row = priority[
        priority["subscriber_id"] == subscriber_id
    ]

    if priority_row.empty:
        raise ValueError(
            f"{subscriber_id} is not in retention_priority.csv"
        )

    csv_probability = float(
        priority_row.iloc[0]["churn_probability"]
    )

    assert round(churn_probability, 4) == round(csv_probability, 4), (
        f"Probability mismatch for {subscriber_id}: "
        f"model={churn_probability:.6f}, "
        f"CSV={csv_probability:.6f}"
    )

    # 5. Determine risk band
    if churn_probability >= 0.40:
        risk_band = "High"
    elif churn_probability >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    # 6. Read segment name
    segments = pd.read_csv(
        ROOT / "outputs" / "segments.csv"
    )

    segment_row = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    if segment_row.empty:
        raise ValueError(f"Segment not found for {subscriber_id}")

    segment = str(segment_row.iloc[0]["segment_name"])

    # 7. Retrieve top three policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{n_failed} failed recharges"
    )

    retrieved = retrieve_policy(query, top_k=3)

    if len(retrieved) != 3:
        raise ValueError("Expected exactly three policy chunks.")

    policy_context = "\n\n".join(
        f'[{item["source"]}]\n{item["document"]}'
        for item in retrieved
    )

    # 8. Build the required user message
    user_prompt = f"""FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {n_failed}
segment: {segment}

POLICY CONTEXT:
{policy_context}"""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    # 9. Generate and validate the response
    validated_brief = None
    last_error = None

    for attempt in range(3):

        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:
            parsed = json.loads(response)
            validated_brief = RetentionBrief(**parsed)

            if validated_brief.subscriber_id != subscriber_id:
                raise ValueError("Subscriber ID does not match.")

            if validated_brief.risk_band != risk_band:
                raise ValueError("Risk band does not match.")

            policy_files = {
                p.name for p in (ROOT / "data" / "policies").glob("*.txt")
            }

            if validated_brief.policy_source not in policy_files:
                raise ValueError("Policy source is not a real policy file.")

            if validated_brief.policy_source != "retention_offers_policy.txt":
                raise ValueError("Brief must cite retention_offers_policy.txt.")

            expected_action = get_expected_action(
                risk_band, tenure_months, n_failed
            )

            if validated_brief.recommended_action != expected_action:
                raise ValueError("Recommended action violates policy rules.")

            break

        except (json.JSONDecodeError, ValidationError, ValueError) as exc:

            last_error = str(exc)

            if attempt == 2:
                raise RuntimeError(
                    f"Could not validate brief for {subscriber_id}: "
                    f"{last_error}"
                )

            retry_prompt = (
                user_prompt
                + "\n\nVALIDATION ERROR: "
                + last_error
                + "\nReturn a corrected JSON object using the same facts "
                  "and policy context."
            )

            messages.extend([
                {"role": "assistant", "content": response},
                {"role": "user", "content": retry_prompt}
            ])

    if validated_brief is None:
        raise RuntimeError(f"Brief validation failed for {subscriber_id}")

    # 10. Return complete result
    return {
        "subscriber_id": subscriber_id,
        "churn_probability": round(churn_probability, 6),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment,
        "brief": validated_brief.model_dump()
        if hasattr(validated_brief, "model_dump")
        else validated_brief.dict()
    }


if __name__ == "__main__":

    priority = pd.read_csv(
        ROOT / "outputs" / "retention_priority.csv"
    )

    output_path = ROOT / "outputs" / "retention_briefs.jsonl"

    results = []

    for subscriber_id in priority["subscriber_id"]:

        print(f"Building brief for {subscriber_id}...")

        result = build_brief(subscriber_id)
        results.append(result)

        print(
            f"Risk: {result['risk_band']} | "
            f"Action: {result['brief']['recommended_action']}"
        )

    with open(output_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\nRETENTION BRIEF GENERATION COMPLETE")
    print("Valid briefs:", len(results))
    print("Saved:", output_path)
