from __future__ import annotations

import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data import get_model_data, load_raw_data
from src.model import build_model, save_model


def main():
    X, y = get_model_data(load_raw_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    model = build_model()
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, prediction),
        "roc_auc": roc_auc_score(y_test, probability),
        "confusion_matrix": confusion_matrix(y_test, prediction).tolist(),
        "classification_report": classification_report(
            y_test, prediction, output_dict=True
        ),
    }

    save_model(model)
    Path("models").mkdir(exist_ok=True)
    Path("models/metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    print("\nModel tersimpan di models/random_forest.joblib")


if __name__ == "__main__":
    main()

