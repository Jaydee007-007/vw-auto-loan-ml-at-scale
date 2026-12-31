from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.classification import MultilayerPerceptronClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.functions import vector_to_array

spark = SparkSession.builder.appName("mlp").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

train = spark.read.parquet("/scratch/YOUR_USER/vw_cls_train.parquet").cache()
test = spark.read.parquet("/scratch/YOUR_USER/vw_cls_test.parquet").cache()

# No weightCol here: MLlib's neural network does not support it
# Layers: 7 inputs, one or two hidden layers, 2 outputs (default or not)
mlp = MultilayerPerceptronClassifier(featuresCol="features", labelCol="label",
                                     maxIter=100, blockSize=512, seed=42)
grid = ParamGridBuilder().addGrid(mlp.layers, [[7, 8, 2], [7, 16, 8, 2]]).build()
evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability", metricName="areaUnderPR")

cv = CrossValidator(estimator=mlp, estimatorParamMaps=grid, evaluator=evaluator,
                    numFolds=3, foldCol="fold", seed=42)
cv_model = cv.fit(train)

print("Cross-validation results (AUC-PR on validation folds):")
for params, score in zip(grid, cv_model.avgMetrics):
    print("layers", params[mlp.layers], "AUC-PR", round(score, 5))

best = cv_model.bestModel
print("best layers:", best.getLayers())

pred = best.transform(test).withColumn("p1", vector_to_array("probability")[1]).cache()
n_test = pred.count()
n_default = pred.filter(F.col("label") == 1.0).count()
print("test rows:", n_test, "defaults:", n_default, "random-guess AUC-PR:", n_default / n_test)
print("test AUC-PR:", evaluator.evaluate(pred))
print("test AUC-ROC:", evaluator.setMetricName("areaUnderROC").evaluate(pred))
print("highest score:", pred.agg(F.max("p1")).first()[0])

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

pred.select("assetNumber", "label", "p1").write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_pred_mlp_v2.parquet")
best.write().overwrite().save("/scratch/YOUR_USER/model_mlp_v2")
