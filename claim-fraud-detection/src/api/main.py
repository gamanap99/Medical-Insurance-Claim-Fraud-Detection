from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional
from .fraud_model import FraudScorer
import os

app = FastAPI(title="Claim Fraud Detection API", version="0.1.0")

class Claim(BaseModel):
    claim_id: str
    patient_id: str
    provider_id: str
    date: str
    amount: float
    procedure_code: str
    diagnosis_code: str

class ScoreResponse(BaseModel):
    fraud_probability: float = Field(..., ge=0.0, le=1.0)

@app.on_event("startup")
def _load():
    global scorer
    # Require artifacts (run ETL + feature_store + train first)
    if not (os.path.exists("model_artifacts/fraud_model.joblib") and os.path.exists("model_artifacts/feature_meta.json")):
        raise RuntimeError("Model artifacts not found. Run: etl_spark.py -> feature_store.py -> train_model.py")
    scorer = FraudScorer()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/score", response_model=ScoreResponse)
def score(claim: Claim):
    proba = scorer.score_one(claim.model_dump())
    return {"fraud_probability": proba}
