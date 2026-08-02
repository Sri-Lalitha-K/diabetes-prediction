# Diabetes Prediction (Classification)

A machine learning project to predict whether a patient has diabetes, based on diagnostic health measurements, using the Pima Indians Diabetes dataset.

## Overview

Given features like Glucose level, BMI, Blood Pressure, Insulin, and Pregnancies, the goal is to classify whether a patient's `Outcome` is diabetic (1) or not (0). Multiple classification algorithms were trained and compared.

## Dataset

Pima Indians Diabetes Dataset — 768 patient records with 8 diagnostic features and a binary target (`Outcome`).

## Tech Stack

- **Pandas / NumPy** — data loading and manipulation
- **Seaborn / Matplotlib** — exploratory data analysis and visualization
- **Scikit-learn** — modeling, preprocessing, evaluation

## Approach

1. **EDA**: Explored feature correlations (heatmap), and compared distributions of key features (Pregnancies, Glucose) between diabetic and non-diabetic patients using KDE and violin plots.
2. **Data cleaning**: Identified biologically invalid `0` values in Glucose, BloodPressure, BMI, SkinThickness, and Insulin, and imputed them using median/mean values.
3. **Modeling**: Trained and compared three classifiers:
   - **K-Nearest Neighbors** — tuned `n_neighbors` (1–10) by plotting train vs. test accuracy to select the optimal K
   - **Decision Tree** — evaluated with and without `max_depth` restriction to control overfitting
   - **MLP (Neural Network)** — trained both with and without `StandardScaler`-applied features, to demonstrate the impact of feature scaling on neural network performance

## Results

- Compared training vs. test accuracy across all three models to assess overfitting/underfitting.
- Demonstrated that feature scaling meaningfully improved MLP performance.

## What This Project Demonstrates

- Practical data cleaning judgment (recognizing invalid zero-values as missing data, not true zeros)
- Hyperparameter tuning via train/test accuracy curves
- Comparative evaluation across distance-based, tree-based, and neural network models
- Understanding of when feature scaling matters (and when it doesn't)

## Possible Extensions

- Add precision, recall, F1-score, and ROC-AUC (accuracy alone is a weak metric for potentially imbalanced medical data)
- Cross-validation instead of a single train/test split
- Try ensemble methods (Random Forest, Gradient Boosting) for comparison

## How to Run

```bash
pip install pandas numpy seaborn matplotlib scikit-learn
jupyter notebook diabetes_prediction.ipynb
```
