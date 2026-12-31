from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.functions import vector_to_array

spark = SparkSession.builder.appName("logreg").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

train = spark.read.parquet("/scratch/YOUR_USER/vw_cls_train.parquet").cache()
test = spark.read.parquet("/scratch/YOUR_USER/vw_cls_test.parquet").cache()

# Class weights come from the weight column
lr = LogisticRegression(featuresCol="features", labelCol="label", weightCol="weight", maxIter=50)
grid = (ParamGridBuilder()
        .addGrid(lr.regParam, [0.0001, 0.001, 0.01])
        .addGrid(lr.elasticNetParam, [0.0, 1.0])
        .build())
evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")

# foldCol keeps all months of a loan in the same fold
cv = CrossValidator(estimator=lr, estimatorParamMaps=grid, evaluator=evaluator,
                    numFolds=3, foldCol="fold", seed=42)
cv_model = cv.fit(train)

print("Cross-validation results (AUC-PR on validation folds):")
for params, score in zip(grid, cv_model.avgMetrics):
    print("regParam", params[lr.regParam], "elasticNet", params[lr.elasticNetParam], "AUC-PR", round(score, 5))

best = cv_model.bestModel
print("best regParam:", best.getRegParam(), "best elasticNet:", best.getElasticNetParam())

names = ["credit_score", "term", "ltv", "payment_to_income", "loan_balance", "loan_age", "new_used_code_2"]
print("intercept:", best.intercept)
for name, coef in zip(names, best.coefficients):
    print(name, round(coef, 4))

# Test scores
pred = best.transform(test).withColumn("p1", vector_to_array("probability")[1]).cache()
n_test = pred.count()
n_default = pred.filter(F.col("label") == 1.0).count()
print("test rows:", n_test, "defaults:", n_default, "random-guess AUC-PR:", n_default / n_test)
print("test AUC-PR:", evaluator.evaluate(pred))
print("test AUC-ROC:", evaluator.setMetricName("areaUnderROC").evaluate(pred))

# Precision and recall at a few cutoffs
for cutoff in [0.5, 0.8, 0.95]:
    flagged = pred.filter(F.col("p1") >= cutoff)
    n_flagged = flagged.count()
    caught = flagged.filter(F.col("label") == 1.0).count()
    precision = caught / n_flagged if n_flagged > 0 else 0.0
    recall = caught / n_default
    print("cutoff", cutoff, "flagged", n_flagged, "caught", caught, "precision", round(precision, 4), "recall", round(recall, 4))

pred.select("assetNumber", "label", "p1").write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_pred_logreg.parquet")
best.write().overwrite().save("/scratch/YOUR_USER/model_logreg")
