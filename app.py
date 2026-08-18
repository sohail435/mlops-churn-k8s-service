import os
import uvicorn
import joblib
import pandas as pd
import mlflow.sklearn
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="SaaS Churn Prediction API")

# --- MLflow Model Registry Logic ---
MODEL_URI = "models:/ChurnPredictionModel/Production"
TRACKING_URI = "file:./mlruns"

def load_model():
    """Attempts to load from MLflow registry, falls back to local pickle."""
    try:
        mlflow.set_tracking_uri(TRACKING_URI)
        print(f"Attempting to load model from: {MODEL_URI}")
        return mlflow.sklearn.load_model(MODEL_URI)
    except Exception as e:
        print(f"Registry load failed, falling back to local file: {e}")
        return joblib.load('model_pipeline.pkl')

# Initialize pipeline on startup
pipeline = load_model()

class ChurnRequest(BaseModel):
    age: int
    plan: str

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: ChurnRequest):
    df = pd.DataFrame([data.model_dump()])
    # Use the dynamically loaded pipeline
    prediction = int(pipeline.predict(df)[0])
    probability = float(pipeline.predict_proba(df)[0][1])
    return {
        "churn_prediction": prediction,
        "churn_probability": probability
    }

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)