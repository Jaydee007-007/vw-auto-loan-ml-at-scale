import math
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import GaussianMixture

spark = SparkSession.builder.appName("gmm3").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

loans = spark.read.parquet("/scratch/YOUR_USER/vw_loans_one_row.parquet")

# Evidence for the report: most loans have one of a few fixed terms
loans.groupBy("originalLoanTerm").count().orderBy(F.desc("count")).show(8)

# Term is left out because a bell curve cannot fit a few fixed values
# Loans with no payment-to-income are dropped, not filled, so no value repeats
cols = ["obligorCreditScore", "ltv", "paymentToIncomePercentage", "vehicleValueAmount"]
table = loans.select("assetNumber", *cols).dropna()
n = table.count()
print("loans used:", n)

raw = VectorAssembler(inputCols=cols, outputCol="raw").transform(table)
scaler_model = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True).fit(raw)
data = scaler_model.transform(raw).select("features").cache()
means = scaler_model.mean.toArray()
stds = scaler_model.std.toArray()

d = len(cols)
for k in range(2, 9):
    model = GaussianMixture(k=k, seed=42, maxIter=100, featuresCol="features").fit(data)
    log_like = model.summary.logLikelihood
    # Full covariance: d means and d*(d+1)/2 covariances per group, plus k-1 weights in total
    n_params = k * (d + d * (d + 1) // 2) + (k - 1)
    bic = -2 * log_like + n_params * math.log(n)
    print("k", k, "log-likelihood", round(log_like, 1), "BIC", round(bic, 1), "sizes", model.summary.clusterSizes)
    for weight, row in zip(model.weights, model.gaussiansDF.collect()):
        real = [row["mean"][i] * stds[i] + means[i] for i in range(d)]
        print("   weight", round(weight, 3), "center:", [round(float(x), 3) for x in real])
