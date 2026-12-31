from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

spark = SparkSession.builder.appName("lasso").getOrCreate()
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

lambdas = [1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 3e-1]

# Lasso path: one fit per penalty strength
first_zero = {}
print("lambda | non-zero coefficients | test R2")
for lam in lambdas:
    model = LinearRegression(featuresCol="features", labelCol=target,
                             regParam=lam, elasticNetParam=1.0).fit(train)
    coefs = model.coefficients.toArray()
    print(lam, "|", int((coefs != 0).sum()), "|", round(model.evaluate(test).r2, 4))
    for i in range(len(names)):
        if coefs[i] == 0 and names[i] not in first_zero:
            first_zero[names[i]] = lam

print("order in which coefficients first reach zero (smaller lambda = dies earlier):")
for name, lam in sorted(first_zero.items(), key=lambda item: item[1]):
    print(name, "first zero at lambda", lam)
print("never reached zero:", [n for n in names if n not in first_zero])

# CrossValidator picks lambda by held-out error
lr = LinearRegression(featuresCol="features", labelCol=target)
grid = ParamGridBuilder().addGrid(lr.regParam, lambdas).addGrid(lr.elasticNetParam, [1.0]).build()
evaluator = RegressionEvaluator(labelCol=target, metricName="rmse")
cv = CrossValidator(estimator=lr, estimatorParamMaps=grid, evaluator=evaluator, numFolds=3, seed=42)
cv_model = cv.fit(train)

print("cross-validation RMSE for each lambda:")
for lam, rmse in zip(lambdas, cv_model.avgMetrics):
    print(lam, round(rmse, 6))
best_lambda = lambdas[cv_model.avgMetrics.index(min(cv_model.avgMetrics))]
print("best lambda:", best_lambda)

best = cv_model.bestModel
best_coefs = best.coefficients.toArray()
print("non-zero coefficients at best lambda:", int((best_coefs != 0).sum()), "of", len(names))
print("set to zero at best lambda:", [names[i] for i in range(len(names)) if best_coefs[i] == 0])
test_best = best.evaluate(test)
print("TEST R2 at best lambda:", test_best.r2)
print("TEST MSE at best lambda:", test_best.meanSquaredError)
