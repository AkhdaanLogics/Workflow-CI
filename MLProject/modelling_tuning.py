"""
MLflow Project Entry Point - Hyperparameter Tuning
Criterion 3: MLflow Project for CI/CD
Author: Muhammad Akhdaan
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
import json
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay


def load_preprocessed_data(data_dir: str = None):
    """Load preprocessed data from numpy files."""
    if data_dir is None:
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


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap='Blues', values_format='d')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return cm


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for wine quality model")
    parser.add_argument("--model_type", type=str, default="RandomForest", 
                        choices=["RandomForest", "GradientBoosting", "LogisticRegression"])
    parser.add_argument("--tracking_uri", type=str, default="http://127.0.0.1:5000")
    parser.add_argument("--experiment_name", type=str, default="wine-quality-ci-tuning")
    
    args = parser.parse_args()
    
    # Set MLflow tracking
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    
    # Load data
    print("Loading preprocessed data...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "wine_quality_preprocessing")
    X_train, X_test, y_train, y_test, feature_names, scaler = load_preprocessed_data(data_dir)
    class_names = ['Low', 'Medium', 'High']
    
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Tuning: {args.model_type}")
    
    # Define parameter grids
    param_grids = {
        "RandomForest": {
            "n_estimators": [50, 100],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5],
        },
        "GradientBoosting": {
            "n_estimators": [50, 100],
            "max_depth": [3, 5],
            "learning_rate": [0.05, 0.1],
        },
        "LogisticRegression": {
            "C": [0.1, 1.0, 10.0],
            "solver": ['lbfgs', 'saga'],
        }
    }
    
    models = {
        "RandomForest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000, multi_class='multinomial'),
    }
    
    param_grid = param_grids[args.model_type]
    base_model = models[args.model_type]
    
    # GridSearchCV
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    with mlflow.start_run(run_name=f"{args.model_type}-tuned-ci") as run:
        run_id = run.info.run_id
        print(f"MLflow Run ID: {run_id}")
        
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_cv_score = grid_search.best_score_
        
        print(f"Best CV Score: {best_cv_score:.4f}")
        print(f"Best Params: {best_params}")
        
        # Test evaluation
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        try:
            roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')
        except:
            roc_auc = 0.0
        
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Test F1: {f1:.4f}")
        
        # Manual logging
        for param, value in best_params.items():
            mlflow.log_param(param, value)
        mlflow.log_param("model_type", args.model_type)
        mlflow.log_metric("cv_best_score", best_cv_score)
        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.log_metric("test_precision", precision)
        mlflow.log_metric("test_recall", recall)
        mlflow.log_metric("test_f1", f1)
        mlflow.log_metric("test_roc_auc", roc_auc)
        
        # Artifacts
        cm_path = f"confusion_matrix_{args.model_type}.png"
        cm = plot_confusion_matrix(y_test, y_pred, class_names, cm_path)
        mlflow.log_artifact(cm_path)
        
        # Classification report
        report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
        with open("classification_report.json", 'w') as f:
            json.dump(report, f, indent=2)
        mlflow.log_artifact("classification_report.json")
        
        # Feature importance (if available)
        if hasattr(best_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            importance_df.to_csv("feature_importance.csv", index=False)
            mlflow.log_artifact("feature_importance.csv")
            
            plt.figure(figsize=(10, 6))
            sns.barplot(data=importance_df.head(15), x='importance', y='feature')
            plt.title(f'Feature Importance - {args.model_type}')
            plt.tight_layout()
            plt.savefig(f"feature_importance_{args.model_type}.png", dpi=150)
            plt.close()
            mlflow.log_artifact(f"feature_importance_{args.model_type}.png")
        
        # Log model
        signature = infer_signature(X_train, y_pred)
        mlflow.sklearn.log_model(
            best_model,
            "model",
            signature=signature,
            input_example=X_train[:5]
        )
        
        # Log preprocessing
        mlflow.log_artifact(os.path.join(data_dir, "scaler.pkl"), "preprocessing")
        mlflow.log_artifact(os.path.join(data_dir, "feature_names.txt"), "preprocessing")
        
        print(f"✅ Tuned model logged to MLflow run: {run_id}")


if __name__ == "__main__":
    main()