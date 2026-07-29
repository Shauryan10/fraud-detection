# Fraud Detection using Machine Learning

## Overview

This project detects fraudulent credit card transactions using supervised machine learning techniques. The system preprocesses transaction data, trains classification models, evaluates their performance, and predicts whether a new transaction is fraudulent or legitimate.

---

## Features

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Logistic Regression model
- Random Forest model
- Model comparison
- Fraud prediction
- Model persistence using Joblib

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

---

## Dataset

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place

dataset/creditcard.csv

inside the project.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Train Model

```bash
python main.py
```

---

## Predict Fraud

```bash
python src/predict.py
```

---

## Project Structure

```
fraud-detection/
│
├── assets/
├── dataset/
├── model/
├── notebooks/
├── src/
├── main.py
├── README.md
└── requirements.txt
```

---

## Future Improvements

- XGBoost
- LightGBM
- Deep Learning
- REST API
- Real-time Fraud Detection