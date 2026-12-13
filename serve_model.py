import os
import joblib
import pandas as pd
import traceback
from flask import Flask, request, jsonify

app = Flask(__name__)

MODEL_PATH = "/app/model"
model = None
scaler = None

def load_model():
    global model, scaler
    try:
        print(f"Loading model from {MODEL_PATH}")
        print(f"Model path exists: {os.path.exists(MODEL_PATH)}")
        if os.path.exists(MODEL_PATH):
            print(f"Model path contents: {os.listdir(MODEL_PATH)}")
        
        # Load model and scaler directly with joblib (bypasses MLflow binary compatibility issues)
        model_file = os.path.join(MODEL_PATH, "artifacts", "model.pkl")
        scaler_file = os.path.join(MODEL_PATH, "artifacts", "scaler.pkl")
        
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Model file not found: {model_file}")
        if not os.path.exists(scaler_file):
            raise FileNotFoundError(f"Scaler file not found: {scaler_file}")
        
        model = joblib.load(model_file)
        scaler = joblib.load(scaler_file)
        print(f"✅ Model loaded via joblib from {model_file}")
        print(f"✅ Scaler loaded via joblib from {scaler_file}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        traceback.print_exc()
        raise

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})

@app.route("/invocations", methods=["POST"])
def invocations():
    if model is None or scaler is None:
        return jsonify({"error": "Model not loaded"}), 503
    
    try:
        data = request.get_json()
        if "dataframe_records" in data:
            df = pd.DataFrame(data["dataframe_records"])
        elif "dataframe_split" in data:
            df = pd.DataFrame(**data["dataframe_split"])
        else:
            return jsonify({"error": "Invalid input format"}), 400
        
        # Scale the input data
        scaled = scaler.transform(df)
        predictions = model.predict(scaled)
        return jsonify({"predictions": predictions.tolist()})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=5000)