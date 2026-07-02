# Heart Disease Prediction Using Naive Bayes and Logistic Regression

This project trains two binary classification models to predict whether a patient is likely to have heart disease from 13 medical input values.

## Objective

The module uses historical patient examples from the UCI Cleveland heart disease dataset to train:

- Gaussian Naive Bayes
- Logistic Regression

After training, saved models are reused to predict new patient cases. User input is only used for prediction and does not replace the training dataset.

## Dataset

Source: UCI Heart Disease processed Cleveland dataset.

Local file: `dataset/heart.csv`

The downloaded UCI file was cleaned into this schema:

| Column | Meaning |
| --- | --- |
| age | Patient age |
| sex | Patient sex |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar |
| restecg | Resting ECG result |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression caused by exercise |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels |
| thal | Thalassemia result |
| target | Heart disease result |

Target meaning:

- `0`: No heart disease
- `1`: Heart disease

## Development Stack

- Python 3.11+
- pandas, numpy
- scikit-learn
- matplotlib
- joblib

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Train and Evaluate

```bash
python3 -m src.train_models
```

This creates:

- `models/naive_bayes_model.pkl`
- `models/logistic_regression_model.pkl`
- `models/scaler.pkl`
- `results/evaluation_output.txt`
- `results/confusion_matrix_naive_bayes.png`
- `results/confusion_matrix_logistic_regression.png`
- `results/model_comparison.png`

## Make Predictions

Run the terminal app:

```bash
python3 app.py
```

Or run the sample prediction directly:

```bash
python3 -m src.prediction
```

Example input fields:

```text
age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
```

The output includes:

- Naive Bayes prediction
- Logistic Regression prediction
- Logistic Regression probability
- Final prediction

## Evaluation Results

The exact results are saved in `results/evaluation_output.txt` after training. Logistic Regression is usually the preferred final decision when the two models disagree because it provides a calibrated probability for the positive class.

## Conclusion

This project demonstrates a complete supervised machine learning flow: load a public dataset, clean it, split features and target, scale features, train Gaussian Naive Bayes and Logistic Regression, evaluate both models, save artifacts, and predict new patient cases from user input.
