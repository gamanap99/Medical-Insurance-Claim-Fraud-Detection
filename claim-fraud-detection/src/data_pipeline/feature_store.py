from pyspark.sql import SparkSession, functions as F

def main():
    spark = SparkSession.builder.appName("claims-feature-store").getOrCreate()
    bronze = spark.read.parquet("data/bronze/claims_parquet")

    provider_stats = (bronze.groupBy("provider_id")
        .agg(
            F.count("*").alias("provider_claims"),
            F.avg("amount").alias("provider_amt_avg"),
            F.stddev("amount").alias("provider_amt_std"),
        ))
    patient_stats = (bronze.groupBy("patient_id")
        .agg(
            F.count("*").alias("patient_claims"),
            F.avg("amount").alias("patient_amt_avg"),
        ))
    code_stats = (bronze.groupBy("procedure_code")
        .agg(
            F.count("*").alias("code_count"),
            F.avg("amount").alias("code_amt_avg")
        ))

    provider_stats.write.mode("overwrite").parquet("data/feature_store/provider_stats")
    patient_stats.write.mode("overwrite").parquet("data/feature_store/patient_stats")
    code_stats.write.mode("overwrite").parquet("data/feature_store/code_stats")

    # Export small CSVs for the API to load quickly without Spark
    provider_stats.coalesce(1).write.mode("overwrite").option("header", True).csv("data/feature_store_csv/provider_stats")
    patient_stats.coalesce(1).write.mode("overwrite").option("header", True).csv("data/feature_store_csv/patient_stats")
    code_stats.coalesce(1).write.mode("overwrite").option("header", True).csv("data/feature_store_csv/code_stats")

    spark.stop()

if __name__ == "__main__":
    main()
