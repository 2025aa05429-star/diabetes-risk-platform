
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_FILE = MODEL_DIR / "diabetes_risk_model.joblib"
METRICS_FILE = MODEL_DIR / "model_metrics.json"
IMPORTANCE_FILE = MODEL_DIR / "feature_importance.csv"

TARGET = "diabetes"

NUMERIC_FEATURES = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

CATEGORICAL_FEATURES = [
    "gender",
    "smoking_history"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("model_training")


# --------------------------------------------------
# Training function
# --------------------------------------------------

def train_model():

    logger.info("Starting diabetes prediction model training.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_FILE}. "
            "Run the preprocessing pipeline first."
        )

    # Load dataset
    df = pd.read_csv(DATA_FILE)

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    # Validate target
    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    logger.info("Dataset loaded: %s records.", len(df))
    logger.info(
        "Diabetes class distribution: %s",
        y.value_counts().to_dict()
    )

    # Split before fitting preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Numerical preprocessing
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    # Categorical preprocessing
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            )
        ]
    )

    # Random Forest classifier
    classifier = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    # Complete ML pipeline
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    # Train
    logger.info("Training Random Forest model...")

    model.fit(X_train, y_train)

    logger.info("Model training completed.")

    # Evaluate
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, probabilities)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    # Baseline: always predict the majority class
    baseline_prediction = int(y_train.mode()[0])
    baseline_accuracy = accuracy_score(
        y_test,
        [baseline_prediction] * len(y_test)
    )

    # Feature importance
    feature_names = (
        model.named_steps["preprocessor"].get_feature_names_out()
    )

    importance_values = (
        model.named_steps["classifier"].feature_importances_
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance_values
    }).sort_values(
        "importance",
        ascending=False
    )

    importance_df.to_csv(IMPORTANCE_FILE, index=False)

    # Save trained model
    joblib.dump(model, MODEL_FILE)

    # Metrics
    metrics = {
        "training_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset_records": len(df),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "positive_class_percentage": round(
            float(y.mean() * 100), 2
        ),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "specificity": round(float(specificity), 4),
        "baseline_accuracy": round(
            float(baseline_accuracy), 4
        ),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        },
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        ),
        "top_features": importance_df.head(10).to_dict(
            orient="records"
        )
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Console output
    print("\n" + "=" * 55)
    print("DIABETES RISK MODEL - EVALUATION")
    print("=" * 55)

    print(f"Training records : {len(X_train):,}")
    print(f"Testing records  : {len(X_test):,}")

    print(f"\nAccuracy         : {accuracy:.4f}")
    print(f"Precision        : {precision:.4f}")
    print(f"Recall           : {recall:.4f}")
    print(f"F1 Score         : {f1:.4f}")
    print(f"ROC-AUC          : {roc_auc:.4f}")
    print(f"Specificity      : {specificity:.4f}")
    print(f"Baseline accuracy: {baseline_accuracy:.4f}")

    print("\nConfusion Matrix:")
    print(f"TN: {tn} | FP: {fp}")
    print(f"FN: {fn} | TP: {tp}")

    print("\nTop 10 Important Features:")
    print(importance_df.head(10).to_string(index=False))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nSaved artifacts:")
    print(f"Model      : {MODEL_FILE}")
    print(f"Metrics    : {METRICS_FILE}")
    print(f"Importance : {IMPORTANCE_FILE}")

    logger.info("Model evaluation and artifact saving completed.")

    return metrics


if __name__ == "__main__":
    train_model()
