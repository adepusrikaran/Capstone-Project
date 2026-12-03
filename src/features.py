
import pandas as pd


def build_feature_table(subscribers, recharges):
    """
    Build the same subscriber features used by Part B.

    Reference date: 2026-03-31
    Recharge window: 2025-10-01 to 2026-03-31
    """

    as_of_date = pd.Timestamp("2026-03-31")

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    # Keep recharge records up to the reference date
    recharges = recharges[
        recharges["recharge_date"] <= as_of_date
    ].copy()

    # Last six months
    six_months = recharges[
        recharges["recharge_date"] >= pd.Timestamp("2025-10-01")
    ].copy()

    # Count successful and failed recharges
    recharge_counts = (
        six_months[
            six_months["status"].isin(["success", "failed"])
        ]
        .pivot_table(
            index="subscriber_id",
            columns="status",
            values="recharge_id",
            aggfunc="count",
            fill_value=0
        )
        .reset_index()
    )

    # Ensure both columns exist
    for col in ["success", "failed"]:
        if col not in recharge_counts.columns:
            recharge_counts[col] = 0

    recharge_counts = recharge_counts.rename(columns={
        "success": "n_success_6m",
        "failed": "n_failed_6m"
    })

    # Last successful recharge date
    last_success = (
        recharges[recharges["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .reset_index(name="last_success_date")
    )

    # Merge recharge features
    modeling_table = subscribers.merge(
        recharge_counts[
            ["subscriber_id", "n_success_6m", "n_failed_6m"]
        ],
        on="subscriber_id",
        how="left"
    )

    modeling_table = modeling_table.merge(
        last_success,
        on="subscriber_id",
        how="left"
    )

    # Missing recharge counts become zero
    modeling_table[
        ["n_success_6m", "n_failed_6m"]
    ] = modeling_table[
        ["n_success_6m", "n_failed_6m"]
    ].fillna(0)

    # Calculate recency
    modeling_table["recency_days"] = (
        as_of_date - modeling_table["last_success_date"]
    ).dt.days

    modeling_table = modeling_table.drop(
        columns=["last_success_date"]
    )

    return modeling_table
