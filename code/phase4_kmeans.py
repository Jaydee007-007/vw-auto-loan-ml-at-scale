from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

spark = SparkSession.builder.appName("kmeans").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

loans = spark.read.parquet("/scratch/YOUR_USER/vw_loans_one_row.parquet")
cols = ["obligorCreditScore", "originalLoanTerm", "ltv", "paymentToIncomePercentage", "vehicleValueAmount"]

table = loans.select("assetNumber", *cols)
table.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in cols]).show(vertical=True)

# Fill missing payment-to-income with the median, then drop any other missing rows
median_pti = table.approxQuantile("paymentToIncomePercentage", [0.5], 0.001)[0]
table = table.fillna({"paymentToIncomePercentage": median_pti})
rows_before = table.count()
table = table.dropna()
print("median used for payment-to-income:", median_pti)
print("loans before dropping missing:", rows_before, "after:", table.count())

# Put every column on the same scale
assembler = VectorAssembler(inputCols=cols, outputCol="raw")
raw = assembler.transform(table)
scaler_model = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True).fit(raw)
data = scaler_model.transform(raw).select("assetNumber", *cols, "features").cache()
print("columns:", cols)
print("means:", scaler_model.mean)
print("std devs:", scaler_model.std)
data.write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_cluster_table.parquet")

# KMeans for 2 to 10 groups
evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette", distanceMeasure="squaredEuclidean")
for k in range(2, 11):
    model = KMeans(k=k, seed=42, maxIter=50, featuresCol="features").fit(data)
    cost = model.summary.trainingCost
    score = evaluator.evaluate(model.transform(data))
    print("k", k, "cost", round(cost, 1), "silhouette", round(score, 4), "sizes", model.summary.clusterSizes)
    # Centers converted back to real units
    for center in model.clusterCenters():
        real = center * scaler_model.std.toArray() + scaler_model.mean.toArray()
        print("   center:", [round(float(x), 3) for x in real])
