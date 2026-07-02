# Heart Disease Prediction Web App

A machine learning web application that predicts heart disease risk from patient clinical inputs using Gaussian Naive Bayes and Logistic Regression models trained on the Cleveland heart disease dataset.

## Project Overview

This project combines a complete supervised machine learning workflow with a polished React web interface. The system trains two binary classification models, saves the trained artifacts, and uses those artifacts to generate predictions for new patient records.

The web app starts with a landing page that introduces common heart related diseases, then guides the user through a step-by-step test. After the user completes the questions, the app submits the patient values to the Python backend and returns a final prediction, model probability, model comparison, and plain-language explanation.

This project is for educational and demonstration purposes only. It is not a medical diagnosis tool and should not replace professional clinical advice.

## Key Features

- Landing page with heart health information
- Step-by-step heart disease risk test
- React, TypeScript, Vite, and Tailwind CSS frontend
- Python backend that serves the built frontend and prediction API
- Logistic Regression and Gaussian Naive Bayes models
- Saved model artifacts for repeat predictions
- Probability output from Logistic Regression
- Final result explanation with model agreement details
- Health check endpoint for deployment testing

## Machine Learning Models

The project trains two classification models:

- Gaussian Naive Bayes
- Logistic Regression

When both models agree, the app reports that shared prediction. When they disagree, the app uses the Logistic Regression prediction as the final decision because it also provides a probability score.

## Dataset

The project uses the UCI Cleveland heart disease dataset.

Local dataset files:

- `dataset/heart.csv`
- `dataset/processed.cleveland.data`

The model uses 13 patient input features:

| Column | Meaning |
| --- | --- |
| `age` | Patient age |
| `sex` | Patient sex |
| `cp` | Chest pain type |
| `trestbps` | Resting blood pressure |
| `chol` | Serum cholesterol |
| `fbs` | Fasting blood sugar |
| `restecg` | Resting ECG result |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression caused by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels |
| `thal` | Thalassemia result |

Target values:

- `0`: No heart disease
- `1`: Heart disease

## Tech Stack

- Python
- pandas
- numpy
- scikit-learn
- joblib
- matplotlib
- seaborn
- React
- TypeScript
- Vite
- Tailwind CSS

## Project Structure

```text
.
├── app.py                         # Terminal prediction app
├── web_app.py                     # Python web server and API
├── requirements.txt               # Python dependencies
├── dataset/                       # Heart disease datasets
├── models/                        # Saved model artifacts
├── results/                       # Evaluation outputs and charts
├── src/                           # Data loading, preprocessing, training, prediction
└── frontend/                      # React TypeScript frontend
```

## Setup

Create and activate a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install frontend dependencies:

```bash
cd frontend
npm install
cd ..
```

## Run the Web App

Build the frontend:

```bash
cd frontend
npm run build
cd ..
```

Start the Python web server:

```bash
python3 web_app.py
```

Open the app:

```text
http://127.0.0.1:8000
```

## Development Mode

Run the Python backend in one terminal:

```bash
source venv/bin/activate
python3 web_app.py
```

Run the Vite frontend development server in another terminal:

```bash
cd frontend
npm run dev
```

The Vite development server proxies API requests to the Python backend.

## Train and Evaluate Models

Run:

```bash
python3 -m src.train_models
```

This creates or updates:

- `models/naive_bayes_model.pkl`
- `models/logistic_regression_model.pkl`
- `models/scaler.pkl`
- `models/feature_columns.pkl`
- `results/evaluation_output.txt`
- `results/confusion_matrix_naive_bayes.png`
- `results/confusion_matrix_logistic_regression.png`
- `results/model_comparison.png`

## Terminal Prediction

Run the interactive terminal app:

```bash
python3 app.py
```

Run a sample prediction:

```bash
python3 -m src.prediction
```

## API Endpoints

```text
GET /health
```

Returns a simple server health response.

```text
GET /api/fields
```

Returns the form fields, labels, options, and sample values used by the frontend.

```text
POST /api/predict
```

Accepts patient input values and returns:

- Naive Bayes prediction
- Logistic Regression prediction
- Logistic Regression probability
- Final prediction
- Human-readable result response

## Example Prediction Request

```json
{
  "patient": {
    "age": 52,
    "sex": 1,
    "cp": 4,
    "trestbps": 125,
    "chol": 212,
    "fbs": 0,
    "restecg": 1,
    "thalach": 168,
    "exang": 0,
    "oldpeak": 1,
    "slope": 2,
    "ca": 2,
    "thal": 3
  }
}
```

## Deployment Notes

This project is prepared for Render deployment with:

- `Dockerfile`
- `.dockerignore`
- `render.yaml`

Recommended Render setup:

1. Push this project to GitHub.
2. In Render, create a new Web Service from the GitHub repository.
3. Render should detect the `render.yaml` blueprint and Docker environment.
4. Set the health check path to `/health` if Render asks for one.
5. Deploy.

The Docker build installs Python dependencies, installs frontend dependencies, builds the React app, copies the built frontend into `frontend/dist`, and starts the Python server.

The server is configured to bind to `0.0.0.0` and use Render's `PORT` environment variable. For local development, it still defaults to:

```text
http://127.0.0.1:8000
```

## Disclaimer

This application is a machine learning demonstration based on a public dataset. It explains model output for educational use and should not be used as a substitute for diagnosis, treatment, or advice from a qualified healthcare professional.
