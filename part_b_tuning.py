
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Load modelling table
df = pd.read_csv("data/processed/modeling_table.csv")

# Features and target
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

# Same train / validation / test split
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25, stratify=y_train_val, random_state=42
)

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Logistic Regression pipeline
lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

lr_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

lr_search = GridSearchCV(
    lr_pipeline,
    param_grid=lr_grid,
    scoring="f1",
    cv=cv,
    return_train_score=True
)

lr_search.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION")
print("-------------------")
print("Grid combinations:", len(lr_grid["model__C"]))
print("Best parameters:", lr_search.best_params_)
print("Best CV F1:", round(lr_search.best_score_, 3))

lr_results = pd.DataFrame(lr_search.cv_results_)
lr_best_row = lr_results.loc[lr_search.best_index_]

print("CV F1 Standard Deviation:", round(lr_best_row["std_test_score"], 3))


# Random Forest pipeline
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

rf_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    rf_pipeline,
    param_grid=rf_grid,
    scoring="f1",
    cv=cv,
    return_train_score=True
)

rf_search.fit(X_train, y_train)

print("\nRANDOM FOREST")
print("-------------")
print("Grid combinations:", 45)
print("Total CV fits:", 45 * 5)
print("Best parameters:", rf_search.best_params_)
print("Best CV F1:", round(rf_search.best_score_, 3))

rf_results = pd.DataFrame(rf_search.cv_results_)
rf_best_row = rf_results.loc[rf_search.best_index_]

print("CV F1 Standard Deviation:", round(rf_best_row["std_test_score"], 3))
