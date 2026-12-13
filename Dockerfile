FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model/ ./model/

EXPOSE 5000

# Serve the model using MLflow from local model directory
CMD ["mlflow", "models", "serve", "-m", "/app/model", "-p", "5000", "--no-conda"]