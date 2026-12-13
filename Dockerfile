FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install gunicorn first to avoid version conflicts
RUN pip install --no-cache-dir gunicorn==21.2.0

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model/ ./model/
COPY serve_model.py .

EXPOSE 5000

# Serve the model using custom Flask app
CMD ["python", "serve_model.py"]