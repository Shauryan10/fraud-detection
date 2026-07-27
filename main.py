from src.preprocess import load_data
from src.preprocess import preprocess_data


DATASET_PATH = "dataset/creditcard.csv"


def main():

    df = load_data(DATASET_PATH)

    print("First Five Rows")
    print(df.head())

    print("\nDataset Shape")
    print(df.shape)

    print("\nDataset Info")
    print(df.info())

    X_train, X_test, y_train, y_test = preprocess_data(df)

    print("\nTraining Samples :", len(X_train))
    print("Testing Samples :", len(X_test))


if __name__ == "__main__":
    main()