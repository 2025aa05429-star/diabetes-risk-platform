
import joblib
import pandas as pd

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = PROJECT_ROOT / "models" / "diabetes_risk_model.joblib"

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


class DiabetesPredictor:

    def __init__(self, model_path=MODEL_FILE):

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}"
            )

        self.model = joblib.load(model_path)

    def predict(self, patient_data, threshold=0.30):

        if not 0 < threshold < 1:
            raise ValueError(
                "Threshold must be greater than 0 and less than 1."
            )

        # Convert input into a DataFrame
        input_df = pd.DataFrame(
            [patient_data],
            columns=FEATURES
        )

        # Generate probability
        probability = float(
            self.model.predict_proba(input_df)[0][1]
        )

        # Apply configurable threshold
        prediction = int(probability >= threshold)

        return {
            "prediction": prediction,
            "risk_probability": round(probability, 4),
            "threshold_used": threshold,
            "risk_category": (
                "Higher model-estimated risk"
                if prediction == 1
                else "Lower model-estimated risk"
            ),
            "disclaimer": (
                "Experimental model output based on the "
                "provided dataset. Not a medical diagnosis."
            )
        }


if __name__ == "__main__":

    predictor = DiabetesPredictor()

    sample_patient = {
        "age": 45,
        "hypertension": 0,
        "heart_disease": 0,
        "bmi": 27.5,
        "HbA1c_level": 6.2,
        "blood_glucose_level": 140,
        "gender": "Female",
        "smoking_history": "never"
    }

    result = predictor.predict(
        sample_patient,
        threshold=0.30
    )

    print("\nSample prediction:")
    print(result)
