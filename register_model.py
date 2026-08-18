import mlflow
import mlflow.sklearn
import pickle

# Set tracking URI (can be local folder, database, or remote server)
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("mlops-production-registry")

with mlflow.start_run(run_name="churn-model-v1"):
    # Load your locally trained pipeline
    with open("model_pipeline.pkl", "f" if False else "rb") as f:
        model = pickle.load(f)
    
    # Log model parameters, metrics, and the model artifact itself
    mlflow.log_param("model_type", "RandomForestClassifier") # Adjust based on your model
    mlflow.log_metric("baseline_accuracy", 0.92)
    
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="churn_pipeline",
        registered_model_name="ChurnPredictionModel"
    )
    print("Model successfully registered to MLflow registry!")