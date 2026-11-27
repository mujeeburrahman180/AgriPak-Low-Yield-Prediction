
import pandas as pd
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Project paths
PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load and clean dataset
df = pd.read_csv(DATA_DIR / "crop_data.csv")
df.columns = df.columns.str.strip()
df = df.drop_duplicates()

for col in df.select_dtypes(include="object").columns:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].mode()[0])

for col in df.select_dtypes(include="number").columns:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

df.to_csv(PROCESSED_DIR / "cleaned_data.csv", index=False)

print("1. Data cleaning completed:", df.shape)

# 2. Train-test split
X = df.drop(columns=["low_yield_risk"])
y = df["low_yield_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

train_df = X_train.copy()
train_df["low_yield_risk"] = y_train

test_df = X_test.copy()
test_df["low_yield_risk"] = y_test

train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

print("2. Train-test split completed.")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

# 3. Preprocessing and Logistic Regression
numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(include="object").columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

# 4. Calculate and save metrics
metrics = {
    "model": "Logistic Regression",
    "accuracy": round(accuracy_score(y_test, predictions), 4),
    "precision": round(precision_score(y_test, predictions), 4),
    "recall": round(recall_score(y_test, predictions), 4),
    "f1_score": round(f1_score(y_test, predictions), 4)
}

with open(REPORTS_DIR / "baseline_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("3. Baseline model completed.")
print(metrics)

# 5. Leakage correlation check
encoded_X = pd.get_dummies(X, drop_first=False, dtype=int)
correlations = encoded_X.corrwith(y)

leakage_report = pd.DataFrame({
    "feature": correlations.index,
    "correlation": correlations.values,
    "absolute_correlation": correlations.abs().values
})

leakage_report["flagged"] = (
    leakage_report["absolute_correlation"] > 0.9
)

leakage_report = leakage_report.sort_values(
    "absolute_correlation",
    ascending=False
)

leakage_report.to_csv(
    REPORTS_DIR / "leakage_report.csv",
    index=False
)

print("4. Leakage check completed.")
print("Flagged features:", int(leakage_report["flagged"].sum()))

print("\nALL PIPELINE STEPS COMPLETED SUCCESSFULLY!")
