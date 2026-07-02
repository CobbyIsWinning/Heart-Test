from src.data_loader import FEATURE_COLUMNS
from src.prediction import predict_patient, sample_patient


PROMPTS = {
    "age": "Age",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure",
    "chol": "Serum cholesterol",
    "fbs": "Fasting blood sugar (1 = true, 0 = false)",
    "restecg": "Resting ECG result",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1 = yes, 0 = no)",
    "oldpeak": "Oldpeak",
    "slope": "Slope",
    "ca": "Number of major vessels",
    "thal": "Thalassemia",
}


def read_patient_from_terminal() -> dict:
    patient = {}
    for column in FEATURE_COLUMNS:
        while True:
            raw_value = input(f"{PROMPTS[column]}: ").strip()
            try:
                patient[column] = float(raw_value)
                break
            except ValueError:
                print("Enter a numeric value.")
    return patient


def print_result(result: dict) -> None:
    print("\nPrediction Results")
    print(f"Naive Bayes: {result['naive_bayes_prediction']}")
    print(f"Logistic Regression: {result['logistic_regression_prediction']}")
    print(f"Logistic Regression Probability: {result['logistic_regression_probability']:.2%}")
    print(f"Final Prediction: {result['final_prediction']}")


def main() -> None:
    choice = input("Use sample patient? (y/n): ").strip().lower()
    patient = sample_patient() if choice == "y" else read_patient_from_terminal()
    print_result(predict_patient(patient))


if __name__ == "__main__":
    main()
