# Premier League Match Outcome Predictor

A modular machine learning pipeline and CLI application in Python that predicts Premier League match outcomes (**Home Win**, **Draw**, **Away Win**) along with class probabilities using historical match data and rolling team form metrics.

## Overview

The pipeline fetches multi-season Premier League match statistics, engineers leakage-free rolling form features for each team, trains a tuned multi-class **XGBoost** classifier, and serves predictions through an interactive command-line interface.

### Key Features
* **Automated Data Ingestion:** Pulls match data across five seasons (`2022/23`–`2026/27`) directly from [football-data.co.uk](https://www.football-data.co.uk/).
* **Leakage-Free Feature Engineering:** Computes 3-match rolling averages for goals scored, goals conceded, shots on target, and points (`GF`, `GA`, `ST`, `Pts`) shifted by one match (`shift(1)`) so only prior match history informs each prediction.
* **Temporal Train/Test Split:** Uses a chronological 80/20 split (`shuffle=False`) to preserve time-series integrity and evaluate generalization on future matches.
* **Hyperparameter Tuning & Evaluation:** Optimizes an `XGBClassifier` (`multi:softmax`) via 3-fold `GridSearchCV` over tree depth, learning rate, row subsampling, and column subsampling, and visualizes performance with a confusion matrix.
* **Artifact Persistence:** Serializes the trained model, feature schema, and latest team form tables with `joblib` for fast inference without retraining.

## Project Structure

```text
├── data.py       # Data ingestion, chronological sorting, and rolling form feature engineering
├── train.py      # One-hot encoding, GridSearchCV hyperparameter tuning, evaluation, and artifact export
├── predict.py    # Artifact loading and single-match outcome/probability inference
└── main.py       # Interactive CLI for querying match predictions


## Tech Stack
Language: Python 3

Machine Learning: XGBoost, scikit-learn (GridSearchCV, train_test_split, confusion_matrix)

Data & Persistence: pandas, joblib

Visualization: matplotlib


1. Install Dependencies
pip install pandas xgboost scikit-learn matplotlib joblib

2. Train the Model
python train.py

3. Run Predictions
python main.py


## Example output:
--- Premier League Match Predictor ---

Enter Home Team (or 'exit'): Arsenal
Enter Away Team: Liverpool

Predicted Result: Arsenal Win
Probabilities:
  Liverpool Win: 28.4%
  Draw: 26.1%
  Arsenal Win: 45.5%
