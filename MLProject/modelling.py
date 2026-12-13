"""
MLflow Project Entry Point - Model Training
Criterion 3: MLflow Project for CI/CD
Author: Muhammad Akhdaan
"""

import os
import sys
import argparse
import warnings
import shutil
import cloudpickle
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
import mlflow.pyfunc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from mlflow.models.signature import infer_signature


class WineQualityModel(mlflow.pyfunc.PythonModel):
    """Custom PythonModel for wine quality classification."""
    
    def load_context(self, context):
        import joblib
        self.model = joblib.load(context.artifacts["model"])
        self.scaler = joblib.load(context.artifacts["scaler"])
    
    def predict(self, context, model_input):
        import pandas as pd
        import numpy as np
        if isinstance(model_input, dict):
            if "dataframe_records" in model_input:
                df = pd.DataFrame(model_input["dataframe_records"])
            elif "dataframe_split" in model_input:
                df = pd.DataFrame(**model_input["dataframe_split"])
            else:
                df = pd.DataFrame(model_input)
        elif isinstance(model_input, pd.DataFrame):
            df = model_input
        else:
            df = pd.DataFrame(model_input)
        
        scaled = self.scaler.transform(df)
        return self.model.predict(scaled)


def load_preprocessed_data(data_dir: str = None):
    """Load preprocessed data from numpy files."""
    if data_dir is None:
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(script_dir, "wine_quality_preprocessing")
    
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    
    with open(os.path.join(data_dir, "feature_names.txt"), 'r') as f:
        feature_names = [line.strip() for line in f.readlines()]
    
    scaler = joblib.load(os.path.join(data_dir, "scaler.pkl"))
    
    return X_train, X_test, y_train, y_test, feature_names, scaler


def get_model(model_type: str, **params):
    """Get model instance based on type."""
    models = {
        "RandomForest": RandomForestClassifier,
        "GradientBoosting": GradientBoostingClassifier,
        "LogisticRegression": LogisticRegression,
        "SVC": SVC,
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown model_type: {model_type}. Choose from: {list(models.keys())}")
    
    # Set defaults based on model type
    defaults = {
        "RandomForest": {"n_estimators": 100, "max_depth": 10, "min_samples_split": 5, "min_samples_leaf": 2, "random_state": 42, "n_jobs": -1},
        "GradientBoosting": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1, "random_state": 42},
        "LogisticRegression": {"max_iter": 1000, "random_state": 42, "multi_class": "multinomial"},
        "SVC": {"probability": True, "random_state": 42},
    }
    
    # Merge defaults with provided params
    final_params = {**defaults.get(model_type, {}), **params}
    
    return models[model_type](**final_params)


def main():
    parser = argparse.ArgumentParser(description="Train wine quality classification model")
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--min_samples_split", type=int, default=5)
    parser.add_argument("--min_samples_leaf", type=int, default=2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--model_type", type=str, default="RandomForest")
    parser.add_argument("--tracking_uri", type=str, default="http://127.0.0.1:5000")
    parser.add_argument("--experiment_name", type=str, default="wine-quality-ci")
    
    args = parser.parse_args()
    
    # Set MLflow tracking
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    
    # Enable autolog
    mlflow.sklearn.autolog(log_input_examples=True, log_model_signatures=True)
    
    # Load data
    print("Loading preprocessed data...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "wine_quality_preprocessing")
    X_train, X_test, y_train, y_test, feature_names, scaler = load_preprocessed_data(data_dir)
    
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Model: {args.model_type}")
    
    with mlflow.start_run(run_name=f"{args.model_type}-ci") as run:
        run_id = run.info.run_id
        print(f"MLflow Run ID: {run_id}")
        
        # Prepare model parameters
        model_params = {
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "min_samples_split": args.min_samples_split,
            "min_samples_leaf": args.min_samples_leaf,
            "random_state": args.random_state,
        }
        
        # Filter params based on model type
        if args.model_type in ["LogisticRegression", "SVC"]:
            model_params = {"random_state": args.random_state}
        
        # Train model
        model = get_model(args.model_type, **model_params)
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # Log model with signature (sklearn flavor for MLflow tracking)
        signature = infer_signature(X_train, y_pred)
        mlflow.sklearn.log_model(
            model,
            "model",
            signature=signature,
            input_example=X_train[:5]
        )
        
        # Also save model locally for Docker serving (sklearn flavor)
        local_model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wine-quality-model")
        if os.path.exists(local_model_dir):
            shutil.rmtree(local_model_dir)
        mlflow.sklearn.save_model(model, local_model_dir)
        print(f"✅ Model saved locally (sklearn) to: {local_model_dir}")
        
        # Save model as pyfunc for portable Docker serving
        pyfunc_model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wine-quality-model-pyfunc")
        if os.path.exists(pyfunc_model_dir):
            shutil.rmtree(pyfunc_model_dir)
        
        # Save model and scaler as artifacts for pyfunc
        artifacts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_artifacts")
        if os.path.exists(artifacts_dir):
            shutil.rmtree(artifacts_dir)
        os.makedirs(artifacts_dir)
        
        joblib.dump(model, os.path.join(artifacts_dir, "model.pkl"))
        joblib.dump(scaler, os.path.join(artifacts_dir, "scaler.pkl"))
        
        mlflow.pyfunc.save_model(
            path=pyfunc_model_dir,
            python_model=WineQualityModel(),
            artifacts={
                "model": os.path.join(artifacts_dir, "model.pkl"),
                "scaler": os.path.join(artifacts_dir, "scaler.pkl")
            },
            signature=signature,
            input_example=X_train[:5]
        )
        print(f"✅ Model saved locally (pyfunc) to: {pyfunc_model_dir}")
        
        # Save model for Docker serving (simple joblib format - no MLflow wrapper)
        serving_model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wine-quality-model-serving")
        if os.path.exists(serving_model_dir):
            shutil.rmtree(serving_model_dir)
        os.makedirs(os.path.join(serving_model_dir, "artifacts"))
        joblib.dump(model, os.path.join(serving_model_dir, "artifacts", "model.pkl"))
        joblib.dump(scaler, os.path.join(serving_model_dir, "artifacts", "scaler.pkl"))
        print(f"✅ Model saved for serving to: {serving_model_dir}")
        
        # Log preprocessing artifacts
        mlflow.log_artifact(os.path.join(data_dir, "scaler.pkl"), "preprocessing")
        mlflow.log_artifact(os.path.join(data_dir, "feature_names.txt"), "preprocessing")
        
        print(f"✅ Model logged to MLflow run: {run_id}")
        print(f"View at: {args.tracking_uri}")
        
        return run_id


if __name__ == "__main__":
    main()