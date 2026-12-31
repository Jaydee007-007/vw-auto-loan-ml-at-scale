import math
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.clustering import GaussianMixture

spark = SparkSession.builder.appName("gmm").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

data = spark.read.parquet("/scratch/YOUR_USER/vw_cluster_table.parquet").cache()
n = data.count()
cols = ["obligorCreditScore", "originalLoanTerm", "ltv", "paymentToIncomePercentage", "vehicleValueAmount"]
print("loans:", n)

# Means and std devs in real units, to turn the centers back into everyday numbers
stats = data.agg(*[F.avg(c).alias("mean_" + c) for c in cols], *[F.stddev(c).alias("std_" + c) for c in cols]).first()
means = [stats["mean_" + c] for c in cols]
stds = [stats["std_" + c] for c in cols]

d = len(cols)
for k in range(2, 11):
    model = GaussianMixture(k=k, seed=42, maxIter=100, featuresCol="features").fit(data)
    log_like = model.summary.logLikelihood
    # Full covariance: each group has d means, d*(d+1)/2 covariances, plus k-1 weights in total
    n_params = k * (d + d * (d + 1) // 2) + (k - 1)
    bic = -2 * log_like + n_params * math.log(n)
    print("k", k, "log-likelihood", round(log_like, 1), "BIC", round(bic, 1), "sizes", model.summary.clusterSizes)
    for weight, row in zip(model.weights, model.gaussiansDF.collect()):
        real = [row["mean"][i] * stds[i] + means[i] for i in range(d)]
        print("   weight", round(weight, 3), "center:", [round(float(x), 3) for x in real])
