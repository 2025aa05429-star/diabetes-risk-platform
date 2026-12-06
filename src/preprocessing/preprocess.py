
from pathlib import Path
import json

import pandas as pd
from sklearn.preprocessing import StandardScaler


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" /
    "diabetes_prediction_dataset.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CLEANED_DATA_PATH = PROCESSED_DIR / "cleaned_data.csv"
TRANSFORMED_DATA_PATH = PROCESSED_DIR / "transformed_data.csv"
SUMMARY_PATH = PROCESSED_DIR / "preprocessing_summary.json"


# Dataset configuration
REQUIRED_COLUMNS = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "diabetes"
]

NUMERICAL_COLUMNS = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

CATEGORICAL_COLUMNS = [
    "gender",
    "smoking_history"
]

BINARY_COLUMNS = [
    "hypertension",
    "heart_disease",
    "diabetes"
]


def preprocess_data():

    print("Starting preprocessing...")

    # Create output directory
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    original_rows = len(df)

    print(f"Original dataset shape: {df.shape}")

    # 2. Validate schema
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep only expected columns
    df = df[REQUIRED_COLUMNS].copy()

    # 3. Convert numerical columns
    for column in NUMERICAL_COLUMNS + BINARY_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # 4. Remove exact duplicate records
    duplicate_count = int(df.duplicated().sum())

    df = df.drop_duplicates().reset_index(drop=True)

    # 5. Handle missing numerical values
    missing_before = int(df.isnull().sum().sum())

    for column in NUMERICAL_COLUMNS + BINARY_COLUMNS:
        df[column] = df[column].fillna(
            df[column].median()
        )

    # 6. Handle missing categorical values
    for column in CATEGORICAL_COLUMNS:

        df[column] = df[column].fillna(
            df[column].mode().iloc[0]
            if not df[column].mode().empty
            else "Unknown"
        )

    # 7. Validate binary columns
    for column in BINARY_COLUMNS:

        invalid_values = set(df[column].unique()) - {0, 1}

        if invalid_values:
            raise ValueError(
                f"Invalid values in {column}: {invalid_values}"
            )

        df[column] = df[column].astype(int)

    # 8. Save cleaned dataset before encoding
    df.to_csv(CLEANED_DATA_PATH, index=False)

    # 9. One-hot encode categorical columns
    transformed_df = pd.get_dummies(
        df,
        columns=CATEGORICAL_COLUMNS,
        dtype=int
    )

    # 10. Normalize continuous numerical features
    scaler = StandardScaler()

    transformed_df[NUMERICAL_COLUMNS] = scaler.fit_transform(
        transformed_df[NUMERICAL_COLUMNS]
    )

    # 11. Save transformed dataset
    transformed_df.to_csv(
        TRANSFORMED_DATA_PATH,
        index=False
    )

    # 12. Generate preprocessing summary
    summary = {
        "original_records": original_rows,
        "records_after_cleaning": len(df),
        "duplicate_records_removed": duplicate_count,
        "missing_values_before_imputation": missing_before,
        "missing_values_after_imputation": int(
            df.isnull().sum().sum()
        ),
        "cleaned_columns": len(df.columns),
        "transformed_columns": len(transformed_df.columns)
    }

    with open(SUMMARY_PATH, "w") as file:
        json.dump(summary, file, indent=4)

    print("\nPreprocessing completed!")

    print(f"Cleaned data: {CLEANED_DATA_PATH}")
    print(f"Transformed data: {TRANSFORMED_DATA_PATH}")

    print("\nPreprocessing summary:")
    print(json.dumps(summary, indent=4))

    return df, transformed_df, summary


if __name__ == "__main__":
    preprocess_data()
