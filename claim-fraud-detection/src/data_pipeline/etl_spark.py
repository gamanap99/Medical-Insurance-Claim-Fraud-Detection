from pyspark.sql import SparkSession, functions as F, types as T

def main():
    spark = SparkSession.builder.appName("claims-etl").getOrCreate()
    df = spark.read.option("header", True).csv("data/sample_claims.csv")
    df = (df
        .withColumn("amount", F.col("amount").cast("double"))
        .withColumn("date", F.to_date("date"))
        .withColumn("claim_id", F.col("claim_id"))
        .withColumn("patient_id", F.col("patient_id"))
        .withColumn("provider_id", F.col("provider_id"))
        .withColumn("procedure_code", F.col("procedure_code"))
        .withColumn("diagnosis_code", F.col("diagnosis_code"))
    )
    df = df.dropna(subset=["claim_id","patient_id","provider_id","amount","date"])
    df.write.mode("overwrite").parquet("data/bronze/claims_parquet")
    spark.stop()

if __name__ == "__main__":
    main()
