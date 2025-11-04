import argparse, os, json
import pandas as pd
from joblib import load
from .preprocess import make_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV file with claims to score")
    ap.add_argument("--out", required=True, help="CSV to write predictions")
    args = ap.parse_args()

    model = load("model_artifacts/fraud_model.joblib")
    meta = json.load(open("model_artifacts/feature_meta.json","r"))
    feat_order = meta["features"]

    df = pd.read_csv(args.input)
    X, _ = make_features(df)
    X = X[feat_order]  # align columns
    scores = model.predict_proba(X)[:,1]

    out = df.copy()
    out["fraud_probability"] = scores
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with {len(out)} rows.")

if __name__ == "__main__":
    main()
