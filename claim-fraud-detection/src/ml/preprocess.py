import os, glob
import pandas as pd

def _read_single_csv_from_dir(d):
    files = sorted(glob.glob(os.path.join(d, "*.csv")))
    if not files:
        # spark wrote multiple files; sometimes header in part-000*.csv
        # try to find any part file
        files = sorted(glob.glob(os.path.join(d, "part-*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {d}. Did you run feature_store.py?")
    return pd.read_csv(files[0])

def load_stats(stats_dir="data/feature_store_csv"):
    provider = _read_single_csv_from_dir(os.path.join(stats_dir, "provider_stats"))
    patient = _read_single_csv_from_dir(os.path.join(stats_dir, "patient_stats"))
    code = _read_single_csv_from_dir(os.path.join(stats_dir, "code_stats"))
    return provider, patient, code

def make_features(df_claims: pd.DataFrame, stats_dir="data/feature_store_csv"):
    provider, patient, code = load_stats(stats_dir)

    df = df_claims.copy()
    for col in ["amount"]:
        df[col] = df[col].astype(float)

    df = df.merge(provider, on="provider_id", how="left")
    df = df.merge(patient, on="patient_id", how="left")
    df = df.merge(code, on="procedure_code", how="left")

    # Fill stats for unseen keys
    df["provider_claims"].fillna(0, inplace=True)
    df["provider_amt_avg"].fillna(df["amount"].mean(), inplace=True)
    df["provider_amt_std"].fillna(df["amount"].std() or 1.0, inplace=True)
    df["patient_claims"].fillna(0, inplace=True)
    df["patient_amt_avg"].fillna(df["amount"].mean(), inplace=True)
    df["code_count"].fillna(1, inplace=True)
    df["code_amt_avg"].fillna(df["amount"].mean(), inplace=True)

    # Features
    df["amount_vs_provider_avg"] = (df["amount"] - df["provider_amt_avg"]) / df["provider_amt_std"].replace(0, 1.0)
    df["patient_avg_diff"] = df["amount"] - df["patient_amt_avg"]
    df["code_popularity"] = df["code_count"]
    df["amount"] = df["amount"].astype(float)

    feat_cols = ["amount","amount_vs_provider_avg","patient_avg_diff","code_popularity",
                 "provider_claims","patient_claims"]
    X = df[feat_cols].astype(float)
    return X, feat_cols
