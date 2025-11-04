import json
import pandas as pd
from joblib import load
from ..ml.preprocess import make_features

class FraudScorer:
    def __init__(self, model_path="model_artifacts/fraud_model.joblib", meta_path="model_artifacts/feature_meta.json"):
        self.model = load(model_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.feat_order = self.meta["features"]

    def score_one(self, claim: dict) -> float:
        df = pd.DataFrame([claim])
        X, _ = make_features(df)
        # align columns
        X = X[self.feat_order]
        return float(self.model.predict_proba(X)[0,1])
