from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer
from pyspark.ml.regression import LinearRegression

spark = SparkSession.builder.appName("fit").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

target = "originalInterestRatePercentage"
data = spark.read.parquet("/scratch/YOUR_USER/vw_loans_matrix_v2.parquet")

# 80% train, 20% test. Save both so later steps use the same split.
train, test = data.randomSplit([0.8, 0.2], seed=42)
train.write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_reg_train.parquet")
test.write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_reg_test.parquet")
train = spark.read.parquet("/scratch/YOUR_USER/vw_reg_train.parquet").cache()
test = spark.read.parquet("/scratch/YOUR_USER/vw_reg_test.parquet").cache()
print("train rows:", train.count(), "test rows:", test.count())

# Feature names, in the same order as the features vector
loans = spark.read.parquet("/scratch/YOUR_USER/vw_loans_one_row.parquet")
names = ["obligorCreditScore", "originalLoanTerm", "ltv", "origination_month_index", "subvented"]
for c in ["vehicleNewUsedCode", "vehicleModelName", "obligorGeographicLocation"]:
    labels = StringIndexer(inputCol=c, outputCol="idx", stringOrderType="frequencyAsc").fit(loans).labels
    names += [c + "=" + label for label in labels[:-1]]
print("features:", len(names))

# Plain linear regression, no penalty
lr = LinearRegression(featuresCol="features", labelCol=target, regParam=0.0, solver="normal")
model = lr.fit(train)
fit = model.summary

print("TRAIN R2:", fit.r2)
print("TRAIN adjusted R2:", fit.r2adj)
print("TRAIN MSE:", fit.meanSquaredError)
test_fit = model.evaluate(test)
print("TEST R2:", test_fit.r2)
print("TEST MSE:", test_fit.meanSquaredError)

# F-test for the whole model, from R2, rows and number of predictors
n = fit.numInstances
p = len(names)
f_value = (fit.r2 / p) / ((1 - fit.r2) / (n - p - 1))
print("F-test: F =", f_value, "with", p, "and", n - p - 1, "degrees of freedom")

# Coefficient table. The intercept comes last in the standard errors, t values and p values.
coefs = list(model.coefficients) + [model.intercept]
labels_all = names + ["intercept"]
errors = fit.coefficientStandardErrors
t_values = fit.tValues
p_values = fit.pValues
significant = 0
print("name | coefficient | std error | t | p | 95% CI low | 95% CI high | significant")
for i in range(len(labels_all)):
    low = coefs[i] - 1.96 * errors[i]
    high = coefs[i] + 1.96 * errors[i]
    is_sig = p_values[i] < 0.05
    if is_sig and labels_all[i] != "intercept":
        significant += 1
    print(labels_all[i], "|", round(coefs[i], 6), "|", round(errors[i], 6), "|",
          round(t_values[i], 2), "|", round(p_values[i], 4), "|",
          round(low, 6), "|", round(high, 6), "|", "yes" if is_sig else "no")
print("significant predictors at 0.05:", significant, "of", p)
