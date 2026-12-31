from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans, GaussianMixture

spark = SparkSession.builder.appName("groups").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

labels = spark.read.parquet("/scratch/YOUR_USER/vw_loans_label.parquet").select(
    "assetNumber", F.col("will_default").cast("double").alias("label"))
print("overall default rate:", labels.agg(F.avg("label")).first()[0])


def default_rates(groups):
    joined = labels.join(groups, "assetNumber")
    joined.groupBy("group").agg(
        F.countDistinct("assetNumber").alias("loans"),
        F.count("*").alias("rows"),
        F.sum("label").alias("defaults"),
        F.avg("label").alias("default_rate")).orderBy("group").show()


def real_units(center, means, stds):
    return [round(float(center[i] * stds[i] + means[i]), 3) for i in range(len(means))]


# KMeans, 4 groups, on the 5 columns
cols5 = ["obligorCreditScore", "originalLoanTerm", "ltv", "paymentToIncomePercentage", "vehicleValueAmount"]
table = spark.read.parquet("/scratch/YOUR_USER/vw_cluster_table.parquet").cache()
stats = table.agg(*[F.avg(c).alias("m_" + c) for c in cols5], *[F.stddev(c).alias("s_" + c) for c in cols5]).first()
means5 = [stats["m_" + c] for c in cols5]
stds5 = [stats["s_" + c] for c in cols5]

km = KMeans(k=4, seed=42, maxIter=50, featuresCol="features").fit(table)
print("KMeans groups (credit score, term, loan-to-value, payment-to-income, vehicle value):")
for i, center in enumerate(km.clusterCenters()):
    print("group", i, real_units(center, means5, stds5))
default_rates(km.transform(table).select("assetNumber", F.col("prediction").alias("group")))

# Gaussian mixture, 4 groups, on 4 columns, loans with payment-to-income only
cols4 = ["obligorCreditScore", "ltv", "paymentToIncomePercentage", "vehicleValueAmount"]
loans = spark.read.parquet("/scratch/YOUR_USER/vw_loans_one_row.parquet").select("assetNumber", *cols4).dropna()
raw = VectorAssembler(inputCols=cols4, outputCol="raw").transform(loans)
scaler_model = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True).fit(raw)
data = scaler_model.transform(raw).select("assetNumber", "features").cache()
means4 = scaler_model.mean.toArray()
stds4 = scaler_model.std.toArray()

gmm = GaussianMixture(k=4, seed=42, maxIter=100, featuresCol="features").fit(data)
print("Gaussian mixture groups (credit score, loan-to-value, payment-to-income, vehicle value):")
for i, (weight, row) in enumerate(zip(gmm.weights, gmm.gaussiansDF.collect())):
    print("group", i, "weight", round(weight, 3), real_units(row["mean"], means4, stds4))
default_rates(gmm.transform(data).select("assetNumber", F.col("prediction").alias("group")))
