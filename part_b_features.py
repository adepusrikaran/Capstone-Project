from pathlib import Path
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

# Use the shared Part B / Copilot feature function
import os

ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import build_feature_table

# Load cleaned datasets
subscribers = pd.read_csv(ROOT / "data/clean/subscribers.csv")
recharges = pd.read_csv(ROOT / "data/clean/recharges.csv")

# Build features using the shared function
modeling_table = build_feature_table(subscribers, recharges)

# Save modelling table
os.makedirs(ROOT / "data/processed", exist_ok=True)

modeling_table.to_csv(
    ROOT / "data/processed/modeling_table.csv",
    index=False
)

# Define target and features
numeric_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]

categorical_features = [
    "city", "plan_id", "payment_mode", "auto_renew"
]

X = modeling_table[numeric_features + categorical_features]
y = modeling_table["churned"]

# First split: 80% remaining data and 20% test data
X_remaining, X_test, y_remaining, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second split: 75% train and 25% validation from remaining data
X_train, X_val, y_train, y_val = train_test_split(
    X_remaining, y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)

# Display results
print("MODELLING TABLE")
print("----------------")
print("Shape:", modeling_table.shape)
print("Missing recency_days:", modeling_table["recency_days"].isna().sum())

print("\nSPLIT RESULTS")
print("-------------")
print("Training rows:", len(X_train), "| Churners:", int(y_train.sum()))
print("Validation rows:", len(X_val), "| Churners:", int(y_val.sum()))
print("Test rows:", len(X_test), "| Churners:", int(y_test.sum()))

print("\nFeature counts:")
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Total features:", len(numeric_features) + len(categorical_features))

print("\nSaved: data/processed/modeling_table.csv")
