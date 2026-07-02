from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from src.data_loader import FEATURE_COLUMNS
from src.prediction import predict_patient, sample_patient


ROOT_DIR = Path(__file__).parent
FRONTEND_DIR = ROOT_DIR / "frontend"
FRONTEND_DIST_DIR = FRONTEND_DIR / "dist"
ASSET_PREFIXES = ("/assets/", "/src/")


FIELD_METADATA = {
    "age": {
        "label": "Age",
        "help": "Patient age in years",
        "default": 52,
        "step": 1,
        "unit": "years",
    },
    "sex": {
        "label": "Sex",
        "help": "Choose the patient's recorded sex",
        "default": 1,
        "options": [
            {"value": 0, "label": "Female"},
            {"value": 1, "label": "Male"},
        ],
    },
    "cp": {
        "label": "Chest pain type",
        "help": "Select the closest chest pain category",
        "default": 4,
        "options": [
            {"value": 1, "label": "Typical angina"},
            {"value": 2, "label": "Atypical angina"},
            {"value": 3, "label": "Non-anginal pain"},
            {"value": 4, "label": "Asymptomatic"},
        ],
    },
    "trestbps": {
        "label": "Resting blood pressure",
        "help": "mm Hg",
        "default": 125,
        "step": 1,
        "unit": "mm Hg",
    },
    "chol": {
        "label": "Serum cholesterol",
        "help": "mg/dl",
        "default": 212,
        "step": 1,
        "unit": "mg/dl",
    },
    "fbs": {
        "label": "Fasting blood sugar",
        "help": "Is fasting blood sugar greater than 120 mg/dl?",
        "default": 0,
        "options": [
            {"value": 0, "label": "No"},
            {"value": 1, "label": "Yes"},
        ],
    },
    "restecg": {
        "label": "Resting ECG result",
        "help": "Select the ECG finding",
        "default": 1,
        "options": [
            {"value": 0, "label": "Normal"},
            {"value": 1, "label": "ST-T wave abnormality"},
            {"value": 2, "label": "Probable or definite left ventricular hypertrophy"},
        ],
    },
    "thalach": {
        "label": "Max heart rate achieved",
        "help": "Beats per minute",
        "default": 168,
        "step": 1,
        "unit": "bpm",
    },
    "exang": {
        "label": "Exercise-induced angina",
        "help": "Did exercise trigger angina?",
        "default": 0,
        "options": [
            {"value": 0, "label": "No"},
            {"value": 1, "label": "Yes"},
        ],
    },
    "oldpeak": {
        "label": "Oldpeak",
        "help": "ST depression caused by exercise",
        "default": 1.0,
        "step": 0.1,
        "unit": "ST depression",
    },
    "slope": {
        "label": "ST segment slope",
        "help": "Slope of the peak exercise ST segment",
        "default": 2,
        "options": [
            {"value": 1, "label": "Upsloping"},
            {"value": 2, "label": "Flat"},
            {"value": 3, "label": "Downsloping"},
        ],
    },
    "ca": {
        "label": "Major vessels seen",
        "help": "Number of major vessels colored by fluoroscopy",
        "default": 2,
        "options": [
            {"value": 0, "label": "None"},
            {"value": 1, "label": "One vessel"},
            {"value": 2, "label": "Two vessels"},
            {"value": 3, "label": "Three vessels"},
            {"value": 4, "label": "Four vessels"},
        ],
    },
    "thal": {
        "label": "Thalassemia result",
        "help": "Select the blood disorder test result",
        "default": 3,
        "options": [
            {"value": 3, "label": "Normal"},
            {"value": 6, "label": "Fixed defect"},
            {"value": 7, "label": "Reversible defect"},
        ],
    },
}


def response_json(handler: SimpleHTTPRequestHandler, status: int, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class HeartDiseaseHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        frontend_root = FRONTEND_DIST_DIR if FRONTEND_DIST_DIR.exists() else FRONTEND_DIR
        super().__init__(*args, directory=str(frontend_root), **kwargs)

    def do_GET(self) -> None:
        parsed_path = urlparse(self.path).path
        if parsed_path == "/api/fields":
            fields = [
                {"name": column, **FIELD_METADATA[column]}
                for column in FEATURE_COLUMNS
            ]
            response_json(self, 200, {"fields": fields, "sample": sample_patient()})
            return

        if parsed_path == "/health":
            response_json(
                self,
                200,
                {
                    "status": "ok",
                    "frontend_dist": FRONTEND_DIST_DIR.exists(),
                    "static_root": self.directory,
                },
            )
            return

        requested_file = Path(self.directory, parsed_path.lstrip("/"))
        if parsed_path.startswith(ASSET_PREFIXES) and not requested_file.exists():
            response_json(self, 404, {"error": f"Static asset not found: {parsed_path}"})
            return

        if parsed_path == "/" or not requested_file.exists():
            self.path = "/index.html"

        return super().do_GET()

    def do_POST(self) -> None:
        parsed_path = urlparse(self.path).path
        if parsed_path != "/api/predict":
            response_json(self, 404, {"error": "Not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            payload = json.loads(raw_body or "{}")
            patient = payload.get("patient", payload)
            result = predict_patient(patient)
            result["response"] = build_response_text(result)
            response_json(self, 200, result)
        except Exception as exc:
            response_json(self, 400, {"error": str(exc)})


def build_response_text(result: dict) -> str:
    probability = result["logistic_regression_probability"] * 100
    final_prediction = result["final_prediction"]
    return (
        f"Final prediction: {final_prediction}. "
        f"Logistic Regression estimated a {probability:.1f}% probability for heart disease. "
        f"Naive Bayes predicted {result['naive_bayes_prediction']}, and Logistic Regression "
        f"predicted {result['logistic_regression_prediction']}."
    )


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), HeartDiseaseHandler)
    print(f"Serving React app at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
