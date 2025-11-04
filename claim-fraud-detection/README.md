# Medical Insurance Claim Fraud Detection (End-to-End)

Portfolio-ready project: ETL with **PySpark**, feature store, **scikit-learn** model, **FastAPI** serving, **Airflow** DAGs, **Docker**, tests, and **sample data**.

> ⚠️ For demo only — synthetic data. No PHI. Not for real clinical decisions.

## Features
- **Spark ETL**: CSV → Bronze Parquet, typed columns, basic cleaning
- **Feature Store**: provider/patient/code statistics for inference
- **ML**: RandomForestClassifier fraud model + saved artifacts
- **API**: `/score` endpoint to score a single claim; `/health`
- **Batch**: score a CSV and write predictions
- **Airflow**: example DAG to orchestrate ETL → feature store → train → batch score
- **Docker**: build and run the API in a container
- **Tests**: simple HTTP test for the API

## Quickstart (Local)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) ETL → Bronze
python src/data_pipeline/etl_spark.py

# 2) Build Feature Store (provider/patient/code stats)
python src/data_pipeline/feature_store.py

# 3) Train model
python src/ml/train_model.py

# 4) Run API
uvicorn api.main:app --reload
```

### Score a single claim (example)
```bash
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d '{
  "claim_id":"C999",
  "patient_id":"P010",
  "provider_id":"HOSP-001",
  "date":"2025-09-01",
  "amount":9200.0,
  "procedure_code":"CPT-99233",
  "diagnosis_code":"I10"
}'
```

### Batch scoring
```bash
python src/ml/batch_predict.py --input data/sample_claims.csv --out out/predictions.csv
```

### Docker
```bash
docker build -t claim-fraud-api -f Dockerfile .
docker run -p 8000:8000 claim-fraud-api
```

### Airflow (example)
Use the DAG at `airflow/dags/fraud_pipeline.py` as a template in your Airflow env.

## Repo Layout
```
claim-fraud-detection/
  src/
    api/                 # FastAPI + model wrapper
    ml/                  # training, preprocess, batch predict
    data_pipeline/       # spark etl + feature store
  airflow/dags/          # orchestrates end-to-end
  data/                  # synthetic sample data
  model_artifacts/       # saved models + metadata
  tests/                 # api tests
  Dockerfile, docker-compose.yml, requirements.txt, README.md
```
