import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("model/fraud_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

# Select the first fraud transaction
sample = df[df["Class"] == 1].drop(columns=["Class"]).iloc[[0]]

# Scale Amount exactly like training
sample["Amount"] = scaler.transform(sample[["Amount"]])

# Predict
prediction = model.predict(sample)[0]
probability = model.predict_proba(sample)[0]

print("=" * 50)

print("Actual Class :", "FRAUD")

if prediction == 1:
    print("Predicted    : FRAUD")
else:
    print("Predicted    : LEGITIMATE")

print(f"Fraud Probability : {probability[1]*100:.2f}%")

print("=" * 50)