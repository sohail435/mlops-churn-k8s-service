# 🚀 Production-Ready MLOps Churn Prediction Microservice on Kubernetes

A lightweight, load-balanced Customer Churn Prediction microservice built with **Scikit-Learn**, **FastAPI**, **Docker**, and **Kubernetes (Minikube)**.

---

## 🏗️ Architecture & Workflow

[ Scikit-Learn Model ] ──> [ model_pipeline.pkl ]
│
▼
[ FastAPI Web Server ] ──> [ Docker Container (v2) ]
│
▼
[ Minikube Cluster ] ◄── [ K8s NodePort Service ] ◄── [ kubectl port-forward ] ◄── [ Swagger UI ]
(2 Running Replicas)       (Port 8000)


---

## 🛠️ Tech Stack
* **Machine Learning:** Python 3.11, Scikit-learn, Joblib
* **API Engine:** FastAPI, Uvicorn
* **Containerization:** Docker (`python:3.11-slim`)
* **Orchestration:** Kubernetes (Deployments, NodePort Services, Pod Replicas)
* **Local Cluster:** Minikube, WSL 2

---

## 🚀 Quickstart & Deployment

### 1. Build & Tag Docker Image
```powershell
docker build -t mlops-baseline:v2 .