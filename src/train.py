"""Compare text classifiers, keep the best one, and report test metrics.

Run from the project root:  python -m src.train
"""
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .data import load_clean

SEED = 42
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def candidates() -> dict:
    return {
        "Logistic Regression": LogisticRegression(C=5, max_iter=2000),
        "Linear SVM": LinearSVC(),
        "Naive Bayes": MultinomialNB(alpha=0.1),
    }


def pipeline(model):
    return make_pipeline(
        TfidfVectorizer(stop_words="english", max_df=0.7, min_df=2, sublinear_tf=True), model)


def split():
    df = load_clean()
    return train_test_split(df["content"], df["label"], test_size=0.2,
                            stratify=df["label"], random_state=SEED)


def train() -> tuple:
    X_train, X_test, y_train, y_test = split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_accuracy = {
        name: float(cross_val_score(pipeline(m), X_train, y_train, cv=cv).mean())
        for name, m in candidates().items()
    }
    best = max(cv_accuracy, key=cv_accuracy.get)
    model = pipeline(candidates()[best]).fit(X_train, y_train)
    pred = model.predict(X_test)
    report = {
        "best_model": best,
        "cv_accuracy": cv_accuracy,
        "test": {  # precision, recall and F1 are for the FAKE class
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, pos_label="FAKE"),
            "recall": recall_score(y_test, pred, pos_label="FAKE"),
            "f1": f1_score(y_test, pred, pos_label="FAKE"),
        },
        "baseline_accuracy": float(y_test.value_counts(normalize=True).max()),
        "test_size": len(y_test),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    return model, report


def main() -> None:
    model, report = train()
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
