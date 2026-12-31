from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.functions import vector_to_array

spark = SparkSession.builder.appName("tree").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

train = spark.read.parquet("/scratch/YOUR_USER/vw_cls_train.parquet").cache()
test = spark.read.parquet("/scratch/YOUR_USER/vw_cls_test.parquet").cache()

# Pre-pruning: depth and leaf size limit the tree, since MLlib has no post-pruning
dt = DecisionTreeClassifier(featuresCol="features", labelCol="label", weightCol="weight", seed=42)
grid = (ParamGridBuilder()
        .addGrid(dt.maxDepth, [4, 8, 12])
        .addGrid(dt.minInstancesPerNode, [1000, 10000])
        .addGrid(dt.impurity, ["gini", "entropy"])
        .addGrid(dt.maxBins, [32, 128])
        .build())
evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability", metricName="areaUnderPR")

cv = CrossValidator(estimator=dt, estimatorParamMaps=grid, evaluator=evaluator,
                    numFolds=3, foldCol="fold", seed=42)
cv_model = cv.fit(train)

print("Cross-validation results (AUC-PR on validation folds):")
for params, score in zip(grid, cv_model.avgMetrics):
    print("depth", params[dt.maxDepth], "minLeaf", params[dt.minInstancesPerNode],
          params[dt.impurity], "maxBins", params[dt.maxBins], "AUC-PR", round(score, 5))

best = cv_model.bestModel
print("best depth:", best.getMaxDepth(), "min per leaf:", best.getMinInstancesPerNode(), "impurity:", best.getImpurity(), "maxBins:", best.getMaxBins())
print("tree depth:", best.depth, "nodes:", best.numNodes)

names = ["credit_score", "term", "ltv", "payment_to_income", "loan_balance", "loan_age", "new_used_code_2"]
print("feature importance:")
for name, value in zip(names, best.featureImportances.toArray()):
    print(name, round(value, 4))

# Test scores
pred = best.transform(test).withColumn("p1", vector_to_array("probability")[1]).cache()
n_test = pred.count()
n_default = pred.filter(F.col("label") == 1.0).count()
print("test rows:", n_test, "defaults:", n_default, "random-guess AUC-PR:", n_default / n_test)
print("test AUC-PR:", evaluator.evaluate(pred))
print("test AUC-ROC:", evaluator.setMetricName("areaUnderROC").evaluate(pred))

# Precision and recall at the 0.5 cutoff, then when flagging the top share of riskiest rows
cutoffs = [("cutoff 0.5", 0.5)]
for share in [0.01, 0.05, 0.20]:
    value = pred.approxQuantile("p1", [1 - share], 0.001)[0]
    cutoffs.append(("top " + str(int(share * 100)) + "%", value))

for label, cutoff in cutoffs:
    flagged = pred.filter(F.col("p1") >= cutoff)
    n_flagged = flagged.count()
    caught = flagged.filter(F.col("label") == 1.0).count()
    precision = caught / n_flagged if n_flagged > 0 else 0.0
    recall = caught / n_default
    print(label, "score >=", round(cutoff, 4), "flagged", n_flagged, "caught", caught,
          "precision", round(precision, 4), "recall", round(recall, 4))

pred.select("assetNumber", "label", "p1").write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_pred_tree_v3.parquet")
best.write().overwrite().save("/scratch/YOUR_USER/model_tree_v3")
