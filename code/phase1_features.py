from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import Imputer

spark = SparkSession.builder.appName("features").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

CLEAN = "/scratch/YOUR_USER/vw_loans_clean.parquet"
PTI = "paymentToIncomePercentage"

# Load the clean table and keep it in memory (cache is lazy, count() triggers it)
df = spark.read.parquet(CLEAN)
df = df.withColumn(PTI, F.col(PTI).cast("double"))
df.cache()
print("rows:", df.count())

# Missing payment-to-income before filling
print("PTI nulls before:", df.filter(F.col(PTI).isNull()).count())

# Imputer learns the median with fit(), fills the gaps with transform()
imputer = Imputer(inputCols=[PTI], outputCols=[PTI + "_imp"], strategy="median")
model = imputer.fit(df)
print("median learned:")
model.surrogateDF.show()
df = model.transform(df)

print("PTI nulls after:", df.filter(F.col(PTI + "_imp").isNull()).count())


# Block 2: one row per loan, using its earliest reported month
from pyspark.sql import Window

df = df.withColumn("origination_year", F.year("originationDate"))
df = df.withColumn("origination_month", F.month("originationDate"))

by_loan = Window.partitionBy("assetNumber").orderBy("reportingPeriodBeginningDate")
loans = df.withColumn("row_number", F.row_number().over(by_loan))
loans = loans.filter(F.col("row_number") == 1).drop("row_number")

print("loan-level rows:", loans.count())
print("distinct loans:", df.select("assetNumber").distinct().count())

loans.write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_loans_one_row.parquet")
