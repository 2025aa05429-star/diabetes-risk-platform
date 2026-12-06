
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "diabetes_risk_model.joblib"
OUTPUT_FILE = PROJECT_ROOT / "models" / "threshold_comparison.csv"

FEATURES = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "gender",
    "smoking_history"
]

TARGET = "diabetes"


def evaluate_thresholds():

    df = pd.read_csv(DATA_FILE)

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    # Reproduce the original test split
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = joblib.load(MODEL_FILE)

    probabilities = model.predict_proba(X_test)[:, 1]

    thresholds = [0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20]

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        results.append({
            "threshold": threshold,
            "accuracy": accuracy_score(
                y_test, predictions
            ),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1_score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(OUTPUT_FILE, index=False)

    print("\nTHRESHOLD COMPARISON")
    print("=" * 100)

    print(results_df.to_string(index=False))

    print(f"\nSaved results to: {OUTPUT_FILE}")


if __name__ == "__main__":
    evaluate_thresholds()
