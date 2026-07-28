from src.preprocess import load_data, preprocess_data
from src.train import train_models

DATASET_PATH = "dataset/creditcard.csv"


def main():

    df = load_data(DATASET_PATH)

    print("Dataset Shape:", df.shape)

    X_train, X_test, y_train, y_test = preprocess_data(df)

    train_models(
        X_train,
        X_test,
        y_train,
        y_test
    )


if __name__ == "__main__":
    main()