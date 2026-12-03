import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Load modelling table
df = pd.read_csv("data/processed/modeling_table.csv")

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

leakage_numeric = ["next_cycle_recharge_inr"]
leakage_categorical = ["closure_request_logged"]

y = df["churned"]

# Recreate the same train/validation/test split
X = df[numeric_features + categorical_features]

X_remaining, X_test, y_remaining, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_remaining, y_remaining,
    test_size=0.25, stratify=y_remaining, random_state=42
)

def build_pipeline(numeric_cols, categorical_cols):

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ])

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

# Model 1: Without leakage columns
normal_features = numeric_features + categorical_features

normal_model = build_pipeline(
    numeric_features,
    categorical_features
)

normal_model.fit(X_train[normal_features], y_train)
normal_predictions = normal_model.predict(X_val[normal_features])

# Model 2: With leakage columns
leak_numeric = numeric_features + leakage_numeric
leak_categorical = categorical_features + leakage_categorical
all_features = leak_numeric + leak_categorical

X_train_leak = df.loc[X_train.index, all_features]
X_val_leak = df.loc[X_val.index, all_features]

leak_model = build_pipeline(
    leak_numeric,
    leak_categorical
)

leak_model.fit(X_train_leak, y_train)
leak_predictions = leak_model.predict(X_val_leak)

# Compare validation results
print("VALIDATION RESULTS")
print("------------------")

print("\nWITHOUT LEAKAGE")
print("Accuracy:", round(accuracy_score(y_val, normal_predictions), 3))
print("Churn F1:", round(f1_score(y_val, normal_predictions), 3))

print("\nWITH LEAKAGE")
print("Accuracy:", round(accuracy_score(y_val, leak_predictions), 3))
print("Churn F1:", round(f1_score(y_val, leak_predictions), 3))

print("\nLeakage columns:", leakage_categorical + leakage_numeric)
