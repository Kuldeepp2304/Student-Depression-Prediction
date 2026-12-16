"""Train and evaluate student depression prediction models on the provided dataset."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_depression.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "depression_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

NUMERIC_FEATURES = ["Age", "Current_semester", "CGPA", "Cost_without_study"]
CATEGORICAL_FEATURES = [
    "Gender",
    "Family_background",
    "Relationship_status",
    "Marital_status",
    "Living_style",
    "friend_circle",
    "Health_condition",
    "Home_division",
]
TARGET_COLUMN = "Depression"


def load_and_clean_data(path: Path) -> pd.DataFrame:
    """Load the CSV dataset and normalize string columns."""
    df = pd.read_csv(path)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()
    df = df.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN])
    return df


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Build preprocessing pipeline for numeric and categorical features."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def train_and_evaluate() -> dict:
    """Train candidate models, select the best performer, and persist artifacts."""
    df = load_and_clean_data(DATA_PATH)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = (df[TARGET_COLUMN] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=300,
                        max_depth=14,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=200,
                        learning_rate=0.06,
                        max_depth=4,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.06,
                        max_depth=6,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results: list[dict] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, pipeline in candidates.items():
        cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_auc)), 4),
            "cv_roc_auc_std": round(float(np.std(cv_auc)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        results.append(metrics)

    results.sort(key=lambda r: (r["roc_auc"], r["f1_score"], r["accuracy"]), reverse=True)
    best_result = results[0]
    best_model_name = best_result["model"]
    best_pipeline = fitted_pipelines[best_model_name]

    perm = permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=15, random_state=42, scoring="roc_auc", n_jobs=-1
    )
    feature_importance = sorted(
        [
            {
                "feature": col,
                "importance": round(float(imp), 4),
            }
            for col, imp in zip(feature_cols, perm.importances_mean)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    categorical_options = {
        col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_FEATURES
    }
    numeric_bounds = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
            "mean": round(float(df[col].mean()), 2),
        }
        for col in NUMERIC_FEATURES
    }

    metadata = {
        "best_model": best_model_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_options": categorical_options,
        "numeric_bounds": numeric_bounds,
        "model_comparison": results,
        "feature_importance": feature_importance,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Best model: {summary['best_model']}")
    for row in summary["model_comparison"]:
        print(
            f"{row['model']:22s} | Acc: {row['accuracy']:.4f} | "
            f"F1: {row['f1_score']:.4f} | ROC-AUC: {row['roc_auc']:.4f} | "
            f"CV AUC: {row['cv_roc_auc_mean']:.4f}"
        )
