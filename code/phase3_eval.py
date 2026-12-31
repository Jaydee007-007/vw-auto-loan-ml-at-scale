from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml.evaluation import BinaryClassificationEvaluator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

spark = SparkSession.builder.appName("eval").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

FOLDER = "/scratch/YOUR_USER/"
MODELS = [("Logistic regression", "logreg"), ("Decision tree", "tree_v3"), ("Random forest", "rf"),
          ("Gradient-boosted trees", "gbt"), ("Neural network", "mlp_v2")]
TOP_SHARE = 0.05   # flag the riskiest 5% of loan-months
N_BINS = 200       # points on each ROC curve


# Cross-validation folds are assigned by loan. Check that each fold gets a similar default rate.
train = spark.read.parquet(FOLDER + "vw_cls_train.parquet")
print("Default rate in each cross-validation fold:")
(train.groupBy("fold")
      .agg(F.count("*").alias("rows"), F.sum("label").alias("defaults"), F.avg("label").alias("default_rate"))
      .orderBy("fold").show())


def confusion(pred, flag_col):
    """Confusion counts and rates for a 0/1 flag column."""
    r = pred.agg(
        F.sum(((F.col(flag_col) == 1) & (F.col("label") == 1)).cast("int")).alias("tp"),
        F.sum(((F.col(flag_col) == 1) & (F.col("label") == 0)).cast("int")).alias("fp"),
        F.sum(((F.col(flag_col) == 0) & (F.col("label") == 1)).cast("int")).alias("fn"),
        F.sum(((F.col(flag_col) == 0) & (F.col("label") == 0)).cast("int")).alias("tn"),
    ).first()
    tp, fp, fn, tn = r["tp"], r["fp"], r["fn"], r["tn"]
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "specificity": specificity, "f1": f1, "accuracy": accuracy}


evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="p1")
results = []
curves = []

for title, name in MODELS:
    pred = spark.read.parquet(FOLDER + "vw_pred_" + name + ".parquet")
    n = pred.count()

    # Rank rows from riskiest to safest. Ties are broken by loan ID so the top 5% is exactly 5%.
    rank = Window.orderBy(F.desc("p1"), "assetNumber")
    pred = (pred.withColumn("rank", F.row_number().over(rank))
                .withColumn("flag_half", (F.col("p1") >= 0.5).cast("int"))
                .withColumn("flag_top", (F.col("rank") <= int(n * TOP_SHARE)).cast("int"))
                .withColumn("bin", F.ceil(F.col("rank") * N_BINS / n).cast("int"))
                .cache())

    auc_roc = evaluator.setMetricName("areaUnderROC").evaluate(pred)
    auc_pr = evaluator.setMetricName("areaUnderPR").evaluate(pred)
    for cutoff_name, flag_col in [("score >= 0.5", "flag_half"), ("top 5%", "flag_top")]:
        row = confusion(pred, flag_col)
        row.update({"model": title, "cutoff": cutoff_name, "auc_roc": auc_roc, "auc_pr": auc_pr})
        results.append(row)

    # ROC curve: count defaults and non-defaults in each rank bin (200 small rows), then add them up
    bins = (pred.groupBy("bin")
                .agg(F.sum("label").alias("pos"), F.count("*").alias("total"))
                .orderBy("bin").collect())
    total_pos = sum(b["pos"] for b in bins)
    total_neg = sum(b["total"] - b["pos"] for b in bins)
    fpr, tpr, prec, rec = [0.0], [0.0], [], []
    tp = 0
    fp = 0
    for b in bins:
        tp += b["pos"]
        fp += b["total"] - b["pos"]
        tpr.append(tp / total_pos)
        fpr.append(fp / total_neg)
        rec.append(tp / total_pos)
        prec.append(tp / (tp + fp))
    curves.append((title, fpr, tpr, auc_roc, rec, prec, auc_pr))
    pred.unpersist()


print("Comparison of every classifier on every metric (test set):")
print("model | cutoff | TP | FP | FN | TN | precision | recall | specificity | F1 | accuracy | AUC-ROC | AUC-PR")
for r in results:
    print(r["model"], "|", r["cutoff"], "|", r["tp"], "|", r["fp"], "|", r["fn"], "|", r["tn"], "|",
          round(r["precision"], 4), "|", round(r["recall"], 4), "|", round(r["specificity"], 4), "|",
          round(r["f1"], 4), "|", round(r["accuracy"], 4), "|", round(r["auc_roc"], 4), "|", round(r["auc_pr"], 5))


# Figure: ROC curves
plt.figure(figsize=(7, 6))
for title, fpr, tpr, auc_roc, rec, prec, auc_pr in curves:
    plt.plot(fpr, tpr, label=title + " (AUC " + str(round(auc_roc, 3)) + ")")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess (AUC 0.5)")
plt.xlabel("False positive rate (1 - specificity)")
plt.ylabel("True positive rate (recall)")
plt.title("ROC curves on the test set")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FOLDER + "roc_curves.png", dpi=150)
plt.close()

# Figure: precision-recall curves
base_rate = total_pos / (total_pos + total_neg)
plt.figure(figsize=(7, 6))
for title, fpr, tpr, auc_roc, rec, prec, auc_pr in curves:
    plt.plot(rec, prec, label=title + " (AUC-PR " + str(round(auc_pr, 4)) + ")")
plt.axhline(base_rate, linestyle="--", color="gray", label="Random guess (" + str(round(base_rate, 4)) + ")")
plt.xlabel("Recall (share of defaults caught)")
plt.ylabel("Precision (share of flagged rows that default)")
plt.title("Precision-recall curves on the test set")
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig(FOLDER + "pr_curves.png", dpi=150)
plt.close()

# Figure: confusion matrices when each model flags its riskiest 5%
top_rows = [r for r in results if r["cutoff"] == "top 5%"]
fig, axes = plt.subplots(1, len(top_rows), figsize=(20, 4.5))
for ax, r in zip(axes, top_rows):
    counts = [[r["tn"], r["fp"]], [r["fn"], r["tp"]]]
    shares = [[r["tn"] / (r["tn"] + r["fp"]), r["fp"] / (r["tn"] + r["fp"])],
              [r["fn"] / (r["fn"] + r["tp"]), r["tp"] / (r["fn"] + r["tp"])]]
    image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            color = "white" if shares[i][j] > 0.6 else "black"
            ax.text(j, i, format(counts[i][j], ",") + "\n" + str(round(100 * shares[i][j], 1)) + "%",
                    ha="center", va="center", color=color, fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Not flagged", "Flagged"])
    ax.set_yticks([0, 1])
    if ax is axes[0]:
        ax.set_yticklabels(["No default", "Default"])
        ax.set_ylabel("Actual")
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("Predicted")
    ax.set_title(r["model"])
plt.subplots_adjust(wspace=0.15)
fig.colorbar(image, ax=list(axes), label="Share of the actual class")
fig.suptitle("Confusion matrices when each model flags its riskiest 5% of test loan-months")
plt.savefig(FOLDER + "confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()

print("saved roc_curves.png, pr_curves.png, confusion_matrices.png")
