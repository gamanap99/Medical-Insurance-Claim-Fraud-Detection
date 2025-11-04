from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime

with DAG(
    dag_id="fraud_detection_pipeline",
    start_date=datetime(2024,1,1),
    schedule="@daily",
    catchup=False
) as dag:

    etl = BashOperator(
        task_id="etl_bronze",
        bash_command="python src/data_pipeline/etl_spark.py"
    )

    features = BashOperator(
        task_id="build_feature_store",
        bash_command="python src/data_pipeline/feature_store.py"
    )

    train = BashOperator(
        task_id="train_model",
        bash_command="python src/ml/train_model.py"
    )

    batch = BashOperator(
        task_id="batch_predict",
        bash_command="python -m src.ml.batch_predict --input data/sample_claims.csv --out out/predictions.csv"
    )

    etl >> features >> train >> batch
