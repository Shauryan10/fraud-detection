import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("model/fraud_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

print("=" * 60)
print(" FRAUD DETECTION PREDICTION SYSTEM ")
print("=" * 60)

print("\nChoose a transaction to test:")
print("1. Legitimate Transaction")
print("2. Fraudulent Transaction")

choice = input("\nEnter your choice (1 or 2): ")

if choice == "1":
    sample = (
        df[df["Class"] == 0]
        .drop(columns=["Class"])
        .sample(n=1, random_state=42)
    )
    actual = "LEGITIMATE"

elif choice == "2":
    sample = (
        df[df["Class"] == 1]
        .drop(columns=["Class"])
        .sample(n=1, random_state=42)
    )
    actual = "FRAUD"

else:
    print("\nInvalid Choice!")
    exit()

# Scale Amount
sample["Amount"] = scaler.transform(sample[["Amount"]])

# Prediction
prediction = model.predict(sample)[0]
probability = model.predict_proba(sample)[0]

predicted = "FRAUD" if prediction == 1 else "LEGITIMATE"

print("\n" + "=" * 60)
print(f"Actual Transaction : {actual}")
print(f"Predicted          : {predicted}")
print(f"Fraud Probability  : {probability[1] * 100:.2f}%")
print("=" * 60)