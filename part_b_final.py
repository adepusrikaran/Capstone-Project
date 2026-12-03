
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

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

features = numeric_features + categorical_features

X = df[features]
y = df["churned"]

# Same train / validation / test split
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25, stratify=y_train_val, random_state=42
)

# Preprocessing
def make_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_features),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ])

# Selected Random Forest
rf_model = Pipeline([
    ("preprocessor", make_preprocessor()),
    ("model", RandomForestClassifier(
        max_depth=8,
        max_features=5,
        n_estimators=100,
        random_state=42
    ))
])

# Train using training rows only
rf_model.fit(X_train, y_train)

# Feature importances
preprocessor = rf_model.named_steps["preprocessor"]
feature_names = preprocessor.get_feature_names_out()

importances = rf_model.named_steps["model"].feature_importances_

importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\nTOP 5 RANDOM FOREST FEATURES")
print("----------------------------")
print(importance_table.head(5).to_string(index=False))

# Logistic Regression coefficients
lr_model = Pipeline([
    ("preprocessor", make_preprocessor()),
    ("model", LogisticRegression(C=100, max_iter=1000))
])

lr_model.fit(X_train, y_train)

lr_feature_names = lr_model.named_steps[
    "preprocessor"
].get_feature_names_out()

coefficients = lr_model.named_steps["model"].coef_[0]

coefficient_table = pd.DataFrame({
    "feature": lr_feature_names,
    "coefficient": coefficients
})

print("\nLOGISTIC REGRESSION COEFFICIENTS")
print("--------------------------------")

for feature in [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m"
]:
    result = coefficient_table[
        coefficient_table["feature"] == feature
    ]
    print(result.to_string(index=False))

# Save selected model
os.makedirs("outputs", exist_ok=True)

joblib.dump(rf_model, "outputs/churn_model.joblib")

# Test predictions using selected threshold 0.30
test_probabilities = rf_model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= 0.30).astype(int)

# Save test scores
test_scores = pd.DataFrame({
    "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": test_probabilities,
    "churned": test_predictions
})

test_scores.to_csv("outputs/test_scores.csv", index=False)

print("\nFILES SAVED")
print("-----------")
print("outputs/churn_model.joblib")
print("outputs/test_scores.csv")
print("Test score rows:", len(test_scores))

# Reload model and verify predictions
loaded_model = joblib.load("outputs/churn_model.joblib")

reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]
reloaded_predictions = (reloaded_probabilities >= 0.30).astype(int)

print("\nMODEL RELOAD VERIFICATION")
print("-------------------------")
print(
    "Predictions exactly match:",
    np.array_equal(test_predictions, reloaded_predictions)
)
