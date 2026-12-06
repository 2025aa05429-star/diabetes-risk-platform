
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")  # Headless chart generation

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# -------------------------------------------------
# Project configuration
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "cleaned_data.csv"
)

EDA_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "eda"
MODEL_PATH = (
    PROJECT_ROOT / "models" / "diabetes_risk_model.joblib"
)

FEATURE_IMPORTANCE_CSV = (
    EDA_OUTPUT_DIR / "feature_importance.csv"
)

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
    "heart_disease"
]

sns.set_theme(style="whitegrid")


# -------------------------------------------------
# Helper function to save charts
# -------------------------------------------------

def save_chart(filename):

    output_path = EDA_OUTPUT_DIR / filename

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved chart: {output_path.name}")


def generate_feature_importance(df):

    print("\nGenerating feature importance...")

    # Use the same features as the trained prediction model
    numerical_features = (
        NUMERICAL_COLUMNS + BINARY_COLUMNS
    )

    categorical_features = CATEGORICAL_COLUMNS

    feature_columns = (
        numerical_features + categorical_features
    )

    X = df[feature_columns]
    y = df["diabetes"].astype(int)

    # Reuse the trained model whenever available
    if MODEL_PATH.exists():

        print("Loading existing trained Random Forest model...")

        model = joblib.load(MODEL_PATH)

        feature_names = (
            model.named_steps["preprocessor"]
            .get_feature_names_out()
        )

        importances = (
            model.named_steps["classifier"]
            .feature_importances_
        )

        importance_source = "existing_trained_model"

    else:

        print(
            "Trained model not found. "
            "Training fallback Random Forest for EDA..."
        )

        numerical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median"))
            ]
        )

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore"
                ))
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    numerical_transformer,
                    numerical_features
                ),
                (
                    "categorical",
                    categorical_transformer,
                    categorical_features
                )
            ]
        )

        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        random_state=42,
                        class_weight="balanced",
                        n_jobs=-1
                    )
                )
            ]
        )

        model.fit(X, y)

        feature_names = (
            model.named_steps["preprocessor"]
            .get_feature_names_out()
        )

        importances = (
            model.named_steps["classifier"]
            .feature_importances_
        )

        importance_source = "fallback_eda_model"

    # Create importance dataframe
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    ).reset_index(drop=True)

    # Save complete feature importance results
    importance_df.to_csv(
        FEATURE_IMPORTANCE_CSV,
        index=False
    )

    # Save top features as JSON
    top_features = importance_df.head(15).to_dict(
        orient="records"
    )

    importance_summary = {
        "source": importance_source,
        "total_features": len(importance_df),
        "top_features": top_features
    }

    with open(
        EDA_OUTPUT_DIR / "feature_importance.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            importance_summary,
            file,
            indent=4
        )

    # Visualize top 15 features
    plot_df = importance_df.head(15).sort_values(
        by="importance",
        ascending=True
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=plot_df,
        x="importance",
        y="feature",
        order=plot_df["feature"],
        errorbar=None
    )

    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")

    save_chart("feature_importance.png")

    print("Feature importance generated successfully.")
    print("Importance source:", importance_source)
    print("\nTop 10 features:")
    print(importance_df.head(10).to_string(index=False))

    return importance_df


# -------------------------------------------------
# Main EDA function
# -------------------------------------------------

def run_eda():

    print("\nStarting EDA...")

    EDA_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}. "
            "Run preprocessing first."
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)

    # 1. Descriptive statistics

    numerical_summary = df.describe().T

    numerical_summary.to_csv(
        EDA_OUTPUT_DIR / "numerical_summary.csv"
    )

    categorical_summary = df.describe(
        include="object"
    ).T

    categorical_summary.to_csv(
        EDA_OUTPUT_DIR / "categorical_summary.csv"
    )

    print("Descriptive statistics generated.")

    # 2. Numerical histograms

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10)
    )

    for column, ax in zip(
        NUMERICAL_COLUMNS,
        axes.flatten()
    ):

        sns.histplot(
            data=df,
            x=column,
            kde=True,
            bins=30,
            ax=ax
        )

        ax.set_title(f"Distribution of {column}")

    save_chart("numerical_distributions.png")

    # 3. Numerical box plots

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 9)
    )

    for column, ax in zip(
        NUMERICAL_COLUMNS,
        axes.flatten()
    ):

        sns.boxplot(
            data=df,
            x=column,
            ax=ax
        )

        ax.set_title(f"Box Plot - {column}")

    save_chart("numerical_boxplots.png")

    # 4. Categorical distributions

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 5)
    )

    for column, ax in zip(
        CATEGORICAL_COLUMNS,
        axes
    ):

        sns.countplot(
            data=df,
            x=column,
            order=df[column].value_counts().index,
            ax=ax
        )

        ax.set_title(f"Distribution of {column}")
        ax.tick_params(
            axis="x",
            rotation=30
        )

    save_chart("categorical_distributions.png")

    # 5. Correlation analysis

    correlation_columns = (
        NUMERICAL_COLUMNS +
        BINARY_COLUMNS +
        ["diabetes"]
    )

    correlation_matrix = df[
        correlation_columns
    ].corr(method="pearson")

    correlation_matrix.to_csv(
        EDA_OUTPUT_DIR / "correlation_matrix.csv"
    )

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        center=0
    )

    plt.title("Correlation Heatmap")

    save_chart("correlation_heatmap.png")

    # 6. Diabetes distribution by numerical features

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10)
    )

    for column, ax in zip(
        NUMERICAL_COLUMNS,
        axes.flatten()
    ):

        sns.boxplot(
            data=df,
            x="diabetes",
            y=column,
            ax=ax
        )

        ax.set_title(
            f"{column} by Diabetes Status"
        )

    save_chart("diabetes_bivariate_analysis.png")

    # 7. Diabetes distribution by categorical features

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10)
    )

    for column, ax in zip(
        CATEGORICAL_COLUMNS + BINARY_COLUMNS,
        axes.flatten()
    ):

        sns.barplot(
            data=df,
            x=column,
            y="diabetes",
            errorbar=None,
            ax=ax
        )

        ax.set_title(
            f"Diabetes Prevalence by {column}"
        )

        ax.set_ylabel("Diabetes Proportion")

    save_chart("categorical_diabetes_analysis.png")

    # 8. Binning and prevalence analysis

    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 18, 30, 45, 60, 80],
        labels=[
            "0-18",
            "19-30",
            "31-45",
            "46-60",
            "Above 60"
        ],
        include_lowest=True
    )

    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[0, 18.5, 25, 30, 100],
        labels=[
            "Underweight",
            "Normal",
            "Overweight",
            "Obese"
        ],
        right=False
    )

    df["hba1c_group"] = pd.cut(
        df["HbA1c_level"],
        bins=[0, 5.7, 6.5, 10],
        labels=[
            "Below 5.7",
            "5.7 to below 6.5",
            "6.5 and above"
        ],
        right=False
    )

    bin_columns = [
        "age_group",
        "bmi_category",
        "hba1c_group"
    ]

    prevalence_results = {}

    for column in bin_columns:

        prevalence = (
            df.groupby(
                column,
                observed=False
            )["diabetes"]
            .mean()
            .mul(100)
        )

        prevalence_results[column] = (
            prevalence.round(2).to_dict()
        )

    with open(
        EDA_OUTPUT_DIR / "binning_analysis.json",
        "w"
    ) as file:

        json.dump(
            prevalence_results,
            file,
            indent=4,
            default=str
        )

    generate_feature_importance(df)

    print("\nEDA completed successfully!")

    print("EDA outputs saved to:", EDA_OUTPUT_DIR)


if __name__ == "__main__":
    run_eda()
