import os
import uvicorn
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="SaaS Churn Prediction API")

# Load trained pipeline once on startup
pipeline = joblib.load('model_pipeline.pkl')

class ChurnRequest(BaseModel):
    age: int
    plan: str

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: ChurnRequest):
    df = pd.DataFrame([data.model_dump()])
    prediction = int(pipeline.predict(df)[0])
    probability = float(pipeline.predict_proba(df)[0][1])
    return {
        "churn_prediction": prediction,
        "churn_probability": probability
    }

# 👇 Entry point for Render / local execution
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)