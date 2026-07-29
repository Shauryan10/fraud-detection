import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path):
    return pd.read_csv(path)


def preprocess_data(df):

    print("Checking Missing Values...")
    print(df.isnull().sum())

    print("\nChecking Duplicate Rows...")
    print(df.duplicated().sum())

    df = df.drop_duplicates()

    X = df.drop("Class", axis=1)
    y = df["Class"]

    scaler = StandardScaler()
    
    X["Amount"] = scaler.fit_transform(X[["Amount"]])
    
    import joblib 
    import os
    
    os.makedirs("model", exist_ok=True)
    joblib.dump(scaler, "model/scaler.pkl")

   

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nDataset Successfully Preprocessed!")

    return X_train, X_test, y_train, y_test