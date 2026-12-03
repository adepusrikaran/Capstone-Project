import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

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

X = df[numeric_features + categorical_features]
y = df["churned"]

# Same train/validation/test split
X_remaining, X_test, y_remaining, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_remaining, y_remaining,
    test_size=0.25, stratify=y_remaining, random_state=42
)

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Fit preprocessing only on training rows
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

print("BASELINE")
print("--------")

# Majority class baseline: always predict stays (0)
baseline_predictions = [0] * len(y_val)

print("Accuracy:", round(accuracy_score(y_val, baseline_predictions), 3))
print("Churn F1:", round(f1_score(y_val, baseline_predictions), 3))

# Logistic Regression
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train_processed, y_train)

logistic_predictions = logistic_model.predict(X_val_processed)

print("\nLOGISTIC REGRESSION")
print("-------------------")
print("Accuracy:", round(accuracy_score(y_val, logistic_predictions), 3))
print("Precision:", round(precision_score(y_val, logistic_predictions), 3))
print("Recall:", round(recall_score(y_val, logistic_predictions), 3))
print("Churn F1:", round(f1_score(y_val, logistic_predictions), 3))

# Unrestricted Decision Tree
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train_processed, y_train)

tree_train_predictions = tree_model.predict(X_train_processed)
tree_val_predictions = tree_model.predict(X_val_processed)

print("\nUNRESTRICTED DECISION TREE")
print("-------------------------")
print("Training Accuracy:", round(accuracy_score(y_train, tree_train_predictions), 3))
print("Validation Churn F1:", round(f1_score(y_val, tree_val_predictions), 3))

# Default Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train_processed, y_train)

rf_train_predictions = rf_model.predict(X_train_processed)
rf_val_predictions = rf_model.predict(X_val_processed)

print("\nRANDOM FOREST")
print("-------------")
print("Training Accuracy:", round(accuracy_score(y_train, rf_train_predictions), 3))
print("Validation Churn F1:", round(f1_score(y_val, rf_val_predictions), 3))

# Decision Tree depth sweep from 1 to 10
print("\nDECISION TREE DEPTH SWEEP")
print("-------------------------")

results = []

for depth in range(1, 11):
    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train_processed, y_train)

    train_predictions = model.predict(X_train_processed)
    val_predictions = model.predict(X_val_processed)

    results.append({
        "max_depth": depth,
        "training_accuracy": accuracy_score(y_train, train_predictions),
        "validation_churn_f1": f1_score(y_val, val_predictions)
    })

results_df = pd.DataFrame(results)

print(results_df.round(3).to_string(index=False))

print("\nBest depth:")
print(
    results_df.loc[
        results_df["validation_churn_f1"].idxmax()
    ].to_dict()
)
