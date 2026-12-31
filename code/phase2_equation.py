from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer
from pyspark.ml.regression import LinearRegression

spark = SparkSession.builder.appName("equation").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

target = "originalInterestRatePercentage"
train = spark.read.parquet("/scratch/YOUR_USER/vw_reg_train.parquet")

# Feature names, in the same order as the features vector
loans = spark.read.parquet("/scratch/YOUR_USER/vw_loans_one_row.parquet")
names = ["obligorCreditScore", "originalLoanTerm", "ltv", "origination_month_index", "subvented"]
for c in ["vehicleNewUsedCode", "vehicleModelName", "obligorGeographicLocation"]:
    labels = StringIndexer(inputCol=c, outputCol="idx", stringOrderType="frequencyAsc").fit(loans).labels
    names += [c + "=" + label for label in labels[:-1]]

final = LinearRegression(featuresCol="features", labelCol=target, regParam=1e-5, elasticNetParam=1.0).fit(train)
coefs = final.coefficients.toArray()
print("intercept:", final.intercept)
for i in range(len(names)):
    print(names[i], round(coefs[i], 6))
