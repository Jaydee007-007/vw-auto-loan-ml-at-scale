import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer
from pyspark.ml.regression import LinearRegression

spark = SparkSession.builder.appName("final").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

target = "originalInterestRatePercentage"
train = spark.read.parquet("/scratch/YOUR_USER/vw_reg_train.parquet").cache()
test = spark.read.parquet("/scratch/YOUR_USER/vw_reg_test.parquet").cache()
print("train rows:", train.count(), "test rows:", test.count())

# Feature names, in the same order as the features vector
loans = spark.read.parquet("/scratch/YOUR_USER/vw_loans_one_row.parquet")
names = ["obligorCreditScore", "originalLoanTerm", "ltv", "origination_month_index", "subvented"]
for c in ["vehicleNewUsedCode", "vehicleModelName", "obligorGeographicLocation"]:
    labels = StringIndexer(inputCol=c, outputCol="idx", stringOrderType="frequencyAsc").fit(loans).labels
    names += [c + "=" + label for label in labels[:-1]]

# Final model: lasso at the lambda chosen by cross-validation
final = LinearRegression(featuresCol="features", labelCol=target, regParam=1e-5, elasticNetParam=1.0).fit(train)
fit = final.summary
test_fit = final.evaluate(test)
print("TRAIN R2:", fit.r2)
print("TRAIN adjusted R2:", fit.r2adj)
print("TRAIN MSE:", fit.meanSquaredError)
print("TEST R2:", test_fit.r2)
print("TEST MSE:", test_fit.meanSquaredError)

# Pieces of the fitted equation
coefs = final.coefficients.toArray()
print("intercept:", final.intercept)
print("non-zero coefficients:", int((coefs != 0).sum()), "of", len(names))
order = sorted(range(len(names)), key=lambda i: -abs(coefs[i]))
print("15 largest coefficients:")
for i in order[:15]:
    print(names[i], round(coefs[i], 6))

# Plot: a small random sample from each set, for plotting only
columns = ["obligorCreditScore", target, "prediction"]
train_rows = final.transform(train.sample(False, 0.005, seed=42).limit(2000)).select(columns).collect()
test_rows = final.transform(test.sample(False, 0.02, seed=42).limit(2000)).select(columns).collect()

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter([r[0] for r in train_rows], [r[1] * 100 for r in train_rows], s=6, alpha=0.4, label="Train, actual")
ax.scatter([r[0] for r in test_rows], [r[1] * 100 for r in test_rows], s=6, alpha=0.4, label="Test, actual")
ax.scatter([r[0] for r in test_rows], [r[2] * 100 for r in test_rows], s=6, alpha=0.4, label="Test, predicted")
ax.set_xlabel("Credit score")
ax.set_ylabel("Interest rate (%)")
ax.set_title("Interest rate vs credit score: train, test and predicted")
ax.legend()
fig.tight_layout()
fig.savefig("/scratch/YOUR_USER/regression_plot.png", dpi=150)
