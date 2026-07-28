from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
import joblib
import os


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    print("\n", "=" * 50)
    print(model.__class__.__name__)
    print("=" * 50)

    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1 Score :", f1_score(y_test, y_pred))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    return f1_score(y_test, y_pred)


def train_models(X_train, X_test, y_train, y_test):

    logistic = LogisticRegression(max_iter=1000)

    logistic.fit(X_train, y_train)

    log_f1 = evaluate_model(logistic, X_test, y_test)

    forest = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    forest.fit(X_train, y_train)

    rf_f1 = evaluate_model(forest, X_test, y_test)

    best_model = logistic if log_f1 > rf_f1 else forest

    os.makedirs("model", exist_ok=True)

    joblib.dump(best_model, "model/fraud_model.pkl")

    print("\nBest model saved to model/fraud_model.pkl")