import os, json
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from joblib import dump
from .preprocess import make_features

MODEL_DIR = "model_artifacts"
os.makedirs(MODEL_DIR, exist_ok=True)

def synth_labels(df: pd.DataFrame) -> pd.Series:
    # Heuristic: high z-score relative to provider avg and high amount -> likely fraud
    score = 0.6*(df["amount_vs_provider_avg"]>1.5).astype(int) + 0.4*(df["amount"]>1500).astype(int)
    return (score > 0.5).astype(int)

def main():
    claims = pd.read_csv("data/sample_claims.csv")
    X, feat_cols = make_features(claims)
    y = synth_labels(X.assign(amount=claims["amount"]))

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)[:,1]
    auc = roc_auc_score(yte, proba)
    print(f"AUC: {auc:.3f}")

    dump(clf, os.path.join(MODEL_DIR, "fraud_model.joblib"))
    with open(os.path.join(MODEL_DIR, "feature_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"features": list(X.columns)}, f, indent=2)
    print("Saved model_artifacts/fraud_model.joblib and feature_meta.json")

if __name__ == "__main__":
    main()
