import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def load_data(base_dir):
    return (
        np.load(base_dir / "X_train.npy"),
        np.load(base_dir / "X_test.npy"),
        np.load(base_dir / "y_train.npy"),
        np.load(base_dir / "y_test.npy"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--min_samples_split", type=int, default=5)
    parser.add_argument("--min_samples_leaf", type=int, default=2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--model_type", default="RandomForest")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent / "wine_quality_preprocessing"
    X_train, X_test, y_train, y_test = load_data(base_dir)
    with mlflow.start_run(run_name="github-actions-retrain"):
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            random_state=args.random_state,
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        mlflow.log_params(vars(args))
        mlflow.log_metrics({
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, average="macro", zero_division=0),
            "recall": recall_score(y_test, predictions, average="macro", zero_division=0),
            "f1_score": f1_score(y_test, predictions, average="macro", zero_division=0),
        })
        mlflow.sklearn.log_model(
            model, "model", serialization_format="pickle"
        )
        serving_dir = Path(__file__).resolve().parent / "wine-quality-model-serving" / "artifacts"
        serving_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, serving_dir / "model.pkl")
        joblib.dump(joblib.load(base_dir / "scaler.pkl"), serving_dir / "scaler.pkl")
        print(f"Training selesai. Accuracy={accuracy_score(y_test, predictions):.4f}")
