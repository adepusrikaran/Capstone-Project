
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# Load data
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

# Same split
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25, stratify=y_train_val, random_state=42
)

# Preprocessor
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# Tuned models
lr_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(C=100, max_iter=1000))
])

rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        max_depth=8,
        max_features=5,
        n_estimators=100,
        random_state=42
    ))
])

models = {
    "Logistic Regression": lr_model,
    "Random Forest": rf_model
}

thresholds = np.arange(0.10, 0.91, 0.05)

best_thresholds = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]

    best_cost = float("inf")
    best_threshold = None

    print("\n", name)
    print("-" * len(name))

    for threshold in thresholds:

        val_pred = (val_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, val_pred, labels=[0, 1]
        ).ravel()

        cost = (1200 * fn) + (300 * fp)

        print(
            f"Threshold: {threshold:.2f} | "
            f"Cost: INR {cost}"
        )

        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold

    best_thresholds[name] = best_threshold

    print("Best threshold:", round(best_threshold, 2))
    print("Best validation cost: INR", best_cost)

    # Final test evaluation using selected threshold
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, test_pred, labels=[0, 1]
    ).ravel()

    print("\nTEST RESULTS")
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("Precision:", round(precision_score(y_test, test_pred), 3))
    print("Recall:", round(recall_score(y_test, test_pred), 3))
    print("F1:", round(f1_score(y_test, test_pred), 3))

    test_cost = (1200 * fn) + (300 * fp)
    print("Total test cost: INR", test_cost)

    print("No-action cost: INR", 1200 * tp + 1200 * fn)
    print("Offer-everyone cost: INR", 300 * (tn + fp))
