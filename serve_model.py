import os
import mlflow.pyfunc
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)

MODEL_PATH = "/app/model"
model = None

def load_model():
    global model
    try:
        model = mlflow.pyfunc.load_model(MODEL_PATH)
        print(f"✅ Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        raise

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})

@app.route("/invocations", methods=["POST"])
def invocations():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503
    
    try:
        data = request.get_json()
        if "dataframe_records" in data:
            df = pd.DataFrame(data["dataframe_records"])
        elif "dataframe_split" in data:
            df = pd.DataFrame(**data["dataframe_split"])
        else:
            return jsonify({"error": "Invalid input format"}), 400
        
        predictions = model.predict(df)
        return jsonify({"predictions": predictions.tolist()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=5000)