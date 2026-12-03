import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Load modelling table
df = pd.read_csv("data/processed/modeling_table.csv")

# Define features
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

# Recreate the same train/validation/test split
X_remaining, X_test, y_remaining, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_remaining, y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)

# Numeric preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Fit ONLY on training data
X_train_transformed = preprocessor.fit_transform(X_train)

# Transform validation and test data
X_val_transformed = preprocessor.transform(X_val)
X_test_transformed = preprocessor.transform(X_test)

# Get learned statistics
numeric_pipeline = preprocessor.named_transformers_["num"]

age_index = numeric_features.index("age")
tenure_index = numeric_features.index("tenure_months")

median_age = numeric_pipeline.named_steps["imputer"].statistics_[age_index]

scaler_mean_tenure = numeric_pipeline.named_steps["scaler"].mean_[tenure_index]

full_data_mean_tenure = df["tenure_months"].mean()

# Count output columns
feature_names = preprocessor.get_feature_names_out()

# Check missing values after transformation
def has_missing_values(data):
    if hasattr(data, "toarray"):
        return np.isnan(data.data).any()
    return np.isnan(data).any()

print("PREPROCESSING RESULTS")
print("---------------------")
print("Output columns:", len(feature_names))
print("Learned median age:", median_age)
print("Scaler mean tenure:", round(scaler_mean_tenure, 2))
print("Full-data mean tenure:", round(full_data_mean_tenure, 2))

print("\nMISSING VALUE CHECK")
print("-------------------")
print("Training:", has_missing_values(X_train_transformed))
print("Validation:", has_missing_values(X_val_transformed))
print("Test:", has_missing_values(X_test_transformed))

print("\nPreprocessor fitted using training data only.")
