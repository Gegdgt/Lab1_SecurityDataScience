import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, roc_auc_score, roc_curve


def evaluate_model(model, X, y, name):
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    print(f"\n=== {name} ===")
    print(classification_report(y, y_pred))
    print("AUC:", roc_auc_score(y, y_prob))

    fpr, tpr, _ = roc_curve(y, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, y_prob):.2f})")


def run_evaluation():
    df_val = pd.read_csv("data/val.csv")
    df_test = pd.read_csv("data/test.csv")

    X_val = df_val.drop(columns=['status'])
    y_val = df_val['status']

    X_test = df_test.drop(columns=['status'])
    y_test = df_test['status']

    rf = joblib.load("models/random_forest.pkl")
    lr = joblib.load("models/logistic_regression.pkl")

    evaluate_model(rf, X_val, y_val, "Random Forest (Validation)")
    evaluate_model(lr, X_val, y_val, "Logistic Regression (Validation)")

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Validation")
    plt.legend()
    plt.show()
