from pathlib import Path

import joblib
import pandas as pd

from src.data_loader import FEATURE_COLUMNS


MODEL_DIR = Path("models")


def _load_artifacts(model_dir: str | Path = MODEL_DIR) -> tuple:
    model_dir = Path(model_dir)
    naive_bayes = joblib.load(model_dir / "naive_bayes_model.pkl")
    logistic_regression = joblib.load(model_dir / "logistic_regression_model.pkl")
    scaler = joblib.load(model_dir / "scaler.pkl")
    return naive_bayes, logistic_regression, scaler


def _normalize_patient_input(patient_input) -> pd.DataFrame:
    if isinstance(patient_input, dict):
        missing = [column for column in FEATURE_COLUMNS if column not in patient_input]
        if missing:
            raise ValueError(f"Patient input is missing fields: {missing}")
        row = {column: patient_input[column] for column in FEATURE_COLUMNS}
    else:
        values = list(patient_input)
        if len(values) != len(FEATURE_COLUMNS):
            raise ValueError(f"Expected {len(FEATURE_COLUMNS)} values, received {len(values)}")
        row = dict(zip(FEATURE_COLUMNS, values))

    frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    return frame.astype(float)


def label_prediction(value: int) -> str:
    return "Heart Disease" if int(value) == 1 else "No Heart Disease"


def predict_patient(patient_input, model_dir: str | Path = MODEL_DIR) -> dict:
    """Predict heart disease for one patient using both saved models."""
    naive_bayes, logistic_regression, scaler = _load_artifacts(model_dir)
    patient_frame = _normalize_patient_input(patient_input)
    patient_scaled = scaler.transform(patient_frame)

    nb_prediction = int(naive_bayes.predict(patient_scaled)[0])
    lr_prediction = int(logistic_regression.predict(patient_scaled)[0])
    lr_probability = float(logistic_regression.predict_proba(patient_scaled)[0][1])

    final_prediction = nb_prediction if nb_prediction == lr_prediction else lr_prediction

    return {
        "naive_bayes_prediction": label_prediction(nb_prediction),
        "logistic_regression_prediction": label_prediction(lr_prediction),
        "logistic_regression_probability": lr_probability,
        "final_prediction": label_prediction(final_prediction),
    }


def sample_patient() -> dict:
    return {
        "age": 52,
        "sex": 1,
        "cp": 4,
        "trestbps": 125,
        "chol": 212,
        "fbs": 0,
        "restecg": 1,
        "thalach": 168,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 2,
        "thal": 3,
    }


def main() -> None:
    result = predict_patient(sample_patient())
    for key, value in result.items():
        if key == "logistic_regression_probability":
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
