FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY MLProject/modelling.py MLProject/modelling.py
COPY MLProject/wine_quality_preprocessing/ MLProject/wine_quality_preprocessing/

ENV MLFLOW_TRACKING_URI=http://127.0.0.1:5000
ENV EXPERIMENT_NAME=wine-quality-ci

EXPOSE 5000

# Train model and save locally
RUN python MLProject/modelling.py --model_type RandomForest

# Serve the model using MLflow from local model directory
CMD ["mlflow", "models", "serve", "-m", "/app/wine-quality-model", "-p", "5000", "--no-conda"]