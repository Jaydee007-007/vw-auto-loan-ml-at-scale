from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.appName("label").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet("/scratch/YOUR_USER/vw_loans_clean.parquet")

# A month is "bad" if the loan is 60+ days late or the car was repossessed
is_late = F.col("currentDelinquencyStatus") >= 60
is_repo = F.col("repossessedIndicator") == "true"
df = df.withColumn("is_bad", F.when(is_late | is_repo, 1).otherwise(0))

# will_default = 1 if any of the next 6 calendar months of the same loan is bad
next_six_months = Window.partitionBy("assetNumber").orderBy("month_index").rangeBetween(1, 6)
df = df.withColumn("will_default", F.max("is_bad").over(next_six_months))
df = df.fillna({"will_default": 0})

# Keep months where the loan is up to date, and where 6 full months of data follow
last_month = df.agg(F.max("month_index")).first()[0]
print("first month_index:", df.agg(F.min("month_index")).first()[0], "last:", last_month)

labeled = df.filter((F.col("currentDelinquencyStatus") == 0) & (F.col("is_bad") == 0))
labeled = labeled.filter(F.col("month_index") <= last_month - 6)
labeled.cache()
print("labeled rows:", labeled.count())

# Class balance
n_default = labeled.filter(F.col("will_default") == 1).count()
n_ok = labeled.filter(F.col("will_default") == 0).count()
print("will_default = 1:", n_default)
print("will_default = 0:", n_ok)
print("default rate:", n_default / (n_default + n_ok))
print("weight for class 1 (zeros per one):", n_ok / n_default)

labeled.write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_loans_label.parquet")
