from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model_pipeline import load_model, predict

app = FastAPI()

# Chargement du modèle entraîné
MODEL_PATH = "classifier.joblib"
model = load_model(MODEL_PATH)

# Caractéristiques du client
class CustomerFeatures(BaseModel):
    CreditScore: int
    Gender: int
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


# Route de prédiction
@app.post("/predict")
def predict_churn(features: CustomerFeatures):
    try:
        result = predict(model, features.model_dump())
        return {"prediction": result}

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
