from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from src.data_loader import (
    FEATURE_COLUMNS,
    clean_dataset,
    inspect_dataset,
    load_dataset,
    split_features_target,
)
from src.evaluate_models import (
    evaluate_model,
    save_confusion_matrix,
    save_model_comparison,
)
from src.preprocessing import prepare_train_test_data


MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")


def format_metrics(name: str, metrics: dict) -> str:
    matrix = metrics["confusion_matrix"]
    return "\n".join(
        [
            f"{name}",
            f"Accuracy: {metrics['accuracy']:.4f}",
            f"Precision: {metrics['precision']:.4f}",
            f"Recall: {metrics['recall']:.4f}",
            f"F1-score: {metrics['f1_score']:.4f}",
            "Confusion Matrix:",
            str(matrix),
            "Classification Report:",
            metrics["classification_report"],
        ]
    )


def train_and_save(dataset_path: str = "dataset/heart.csv") -> dict:
    """Train both models, save artifacts, and generate evaluation outputs."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_data = load_dataset(dataset_path)
    data = clean_dataset(raw_data)
    X, y = split_features_target(data)
    X_train, X_test, y_train, y_test, scaler = prepare_train_test_data(X, y)

    models = {
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
    }

    metrics_by_model = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics_by_model[name] = evaluate_model(model, X_test, y_test)

    joblib.dump(models["Naive Bayes"], MODEL_DIR / "naive_bayes_model.pkl")
    joblib.dump(models["Logistic Regression"], MODEL_DIR / "logistic_regression_model.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    joblib.dump(FEATURE_COLUMNS, MODEL_DIR / "feature_columns.pkl")

    save_confusion_matrix(
        metrics_by_model["Naive Bayes"]["confusion_matrix"],
        "Naive Bayes Confusion Matrix",
        RESULTS_DIR / "confusion_matrix_naive_bayes.png",
    )
    save_confusion_matrix(
        metrics_by_model["Logistic Regression"]["confusion_matrix"],
        "Logistic Regression Confusion Matrix",
        RESULTS_DIR / "confusion_matrix_logistic_regression.png",
    )
    save_model_comparison(metrics_by_model, RESULTS_DIR / "model_comparison.png")

    summary_lines = [
        "Dataset Inspection",
        str(inspect_dataset(data)),
        "",
        format_metrics("Naive Bayes", metrics_by_model["Naive Bayes"]),
        "",
        format_metrics("Logistic Regression", metrics_by_model["Logistic Regression"]),
    ]
    (RESULTS_DIR / "evaluation_output.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    return metrics_by_model


def main() -> None:
    metrics_by_model = train_and_save()
    for model_name, metrics in metrics_by_model.items():
        print(format_metrics(model_name, metrics))
        print()


if __name__ == "__main__":
    main()
