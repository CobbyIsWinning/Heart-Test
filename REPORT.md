# Short Report

## Project Summary

This project predicts heart disease using previous patient records from the UCI Cleveland heart disease dataset. It trains Gaussian Naive Bayes and Logistic Regression models on 13 medical features and predicts a binary target: heart disease or no heart disease.

## Method

The dataset is loaded from `dataset/heart.csv`, converted to numeric values, cleaned by removing missing values and duplicate rows, and split into input features `X` and target label `y`. The data is divided into 80% training and 20% testing sets. Feature values are scaled with `StandardScaler`.

## Models

Gaussian Naive Bayes was selected because many heart disease features are numerical medical measurements. Logistic Regression was selected because this is a binary classification problem and it provides a probability for the heart disease class.

## Outputs

Training saves both trained models and the scaler in `models/`. Evaluation saves confusion matrix images, an accuracy comparison chart, and a text report in `results/`.

## Prediction Flow

A new patient enters 13 feature values. The saved scaler transforms those values, both models make predictions, Logistic Regression returns the probability of heart disease, and the module returns a final prediction.
