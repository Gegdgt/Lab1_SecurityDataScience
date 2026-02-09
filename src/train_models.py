import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import joblib
import os


def split_data(input_path):
    df = pd.read_csv(input_path)

    X = df.drop(columns=['status'])
    y = df['status']

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.45, random_state=42, stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.67, random_state=42, stratify=y_temp
    )

    os.makedirs("data", exist_ok=True)
    train = X_train.assign(status=y_train)
    val = X_val.assign(status=y_val)
    test = X_test.assign(status=y_test)

    train.to_csv("data/train.csv", index=False)
    val.to_csv("data/val.csv", index=False)
    test.to_csv("data/test.csv", index=False)

    return X_train, y_train


def train_models(X_train, y_train):
    os.makedirs("models", exist_ok=True)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)

    joblib.dump(rf, "models/random_forest.pkl")
    joblib.dump(lr, "models/logistic_regression.pkl")

    return rf, lr
