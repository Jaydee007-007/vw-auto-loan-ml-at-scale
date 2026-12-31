from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.evaluation import BinaryClassificationEvaluator

spark = SparkSession.builder.appName("compare").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

models = ["logreg", "tree_v3", "rf", "gbt", "mlp_v2"]
evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="p1")

for name in models:
    pred = spark.read.parquet("/scratch/YOUR_USER/vw_pred_" + name + ".parquet").cache()
    n_test = pred.count()
    n_default = pred.filter(F.col("label") == 1.0).count()
    auc_pr = evaluator.setMetricName("areaUnderPR").evaluate(pred)
    auc_roc = evaluator.setMetricName("areaUnderROC").evaluate(pred)
    print(name, "AUC-PR", round(auc_pr, 5), "AUC-ROC", round(auc_roc, 4))

    # Sort by score, highest first, and keep exactly the top share of rows
    ranked = pred.orderBy(F.col("p1").desc(), "assetNumber")
    for share in [0.01, 0.05, 0.20]:
        n_flagged = int(n_test * share)
        caught = ranked.limit(n_flagged).filter(F.col("label") == 1.0).count()
        print("   top", int(share * 100), "% flagged", n_flagged, "caught", caught,
              "precision", round(caught / n_flagged, 4), "recall", round(caught / n_default, 4))
    pred.unpersist()
