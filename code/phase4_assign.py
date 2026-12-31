from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans, GaussianMixture
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.functions import vector_to_array
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

spark = SparkSession.builder.appName("assign").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

FOLDER = "/scratch/YOUR_USER/"


# ---------- KMeans: choose k by silhouette and by within-cluster sum of squares ----------
# Same table and settings as phase4_kmeans.py (5 scaled columns, seed 42, 50 iterations)
table = spark.read.parquet(FOLDER + "vw_cluster_table.parquet").cache()
evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette", distanceMeasure="squaredEuclidean")

ks = list(range(2, 11))
costs = []
silhouettes = []
for k in ks:
    model = KMeans(k=k, seed=42, maxIter=50, featuresCol="features").fit(table)
    costs.append(model.summary.trainingCost)
    silhouettes.append(evaluator.evaluate(model.transform(table)))
    print("k", k, "cost", round(costs[-1], 1), "silhouette", round(silhouettes[-1], 4))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(ks, costs, marker="o", label="Within-cluster sum of squares")
axes[0].axvline(4, linestyle="--", color="gray", label="Chosen k = 4")
axes[0].set_xlabel("Number of groups (k)")
axes[0].set_ylabel("Within-cluster sum of squares")
axes[0].set_title("KMeans cost by number of groups")
axes[0].legend()
axes[1].plot(ks, silhouettes, marker="o", color="tab:orange", label="Silhouette score")
axes[1].axvline(4, linestyle="--", color="gray", label="Chosen k = 4")
axes[1].set_xlabel("Number of groups (k)")
axes[1].set_ylabel("Silhouette score")
axes[1].set_title("KMeans silhouette by number of groups")
axes[1].legend()
plt.tight_layout()
plt.savefig(FOLDER + "kmeans_choose_k.png", dpi=150)
plt.close()


# ---------- The two final models, same settings as phase4_groups.py ----------
km = KMeans(k=4, seed=42, maxIter=50, featuresCol="features").fit(table)
hard = km.transform(table).select("assetNumber", F.col("prediction").alias("kmeans_group"))

cols4 = ["obligorCreditScore", "ltv", "paymentToIncomePercentage", "vehicleValueAmount"]
loans = spark.read.parquet(FOLDER + "vw_loans_one_row.parquet").select("assetNumber", *cols4).dropna()
raw = VectorAssembler(inputCols=cols4, outputCol="raw").transform(loans)
scaler_model = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True).fit(raw)
data = scaler_model.transform(raw).select("assetNumber", "features").cache()
gmm = GaussianMixture(k=4, seed=42, maxIter=100, featuresCol="features").fit(data)

# Soft assignments: each loan gets a probability for every mixture group.
# The highest of the four says how sure the mixture is about that loan.
soft = (gmm.transform(data)
           .withColumn("top_prob", F.array_max(vector_to_array("probability")))
           .select("assetNumber", F.col("prediction").alias("gmm_group"), "top_prob")
           .cache())
n = soft.count()
print("loans in the mixture:", n)
print("average highest probability:", soft.agg(F.avg("top_prob")).first()[0])

bands = (soft.withColumn("band", F.when(F.col("top_prob") >= 0.9, "0.9 or more")
                                  .when(F.col("top_prob") >= 0.7, "0.7 to 0.9")
                                  .when(F.col("top_prob") >= 0.5, "0.5 to 0.7")
                                  .otherwise("under 0.5"))
             .groupBy("band").count()
             .withColumn("share", F.col("count") / n))
print("How sure the mixture is about each loan (highest group probability):")
bands.orderBy(F.desc("band")).show()

print("Average highest probability in each mixture group:")
soft.groupBy("gmm_group").agg(F.count("*").alias("loans"), F.avg("top_prob").alias("avg_top_prob")).orderBy("gmm_group").show()

# Histogram of the highest probability, counted in Spark in 0.05-wide bins
hist = (soft.withColumn("bin", F.floor(F.col("top_prob") / 0.05) * 0.05)
            .groupBy("bin").count().orderBy("bin").collect())
plt.figure(figsize=(8, 5))
plt.bar([r["bin"] + 0.025 for r in hist], [r["count"] for r in hist], width=0.045, label="Loans")
plt.axvline(0.9, linestyle="--", color="gray", label="0.9 (a confident assignment)")
plt.xlabel("Highest group probability for a loan")
plt.ylabel("Number of loans")
plt.title("Gaussian mixture soft assignments (465,910 loans)")
plt.legend()
plt.tight_layout()
plt.savefig(FOLDER + "gmm_soft_assignments.png", dpi=150)
plt.close()


# ---------- Hard (KMeans) against soft (mixture) assignments for the same loans ----------
both = hard.join(soft, "assetNumber")
print("loans in both models:", both.count())
cross = both.groupBy("kmeans_group", "gmm_group").count().collect()
counts = [[0] * 4 for _ in range(4)]
for r in cross:
    counts[r["kmeans_group"]][r["gmm_group"]] = r["count"]
print("rows: KMeans group 0-3, columns: mixture group 0-3")
for i in range(4):
    print("KMeans", i, counts[i])

print("Average highest mixture probability for each KMeans group:")
both.groupBy("kmeans_group").agg(F.avg("top_prob").alias("avg_top_prob")).orderBy("kmeans_group").show()

shares = [[c / sum(row) for c in row] for row in counts]
fig, ax = plt.subplots(figsize=(7, 5.5))
image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        color = "white" if shares[i][j] > 0.6 else "black"
        ax.text(j, i, format(counts[i][j], ",") + "\n" + str(round(100 * shares[i][j], 1)) + "%",
                ha="center", va="center", color=color, fontsize=9)
ax.set_xticks(range(4))
ax.set_xticklabels(["Mixture " + str(j) for j in range(4)])
ax.set_yticks(range(4))
ax.set_yticklabels(["KMeans " + str(i) for i in range(4)])
ax.set_xlabel("Gaussian mixture group (soft, shown by most likely group)")
ax.set_ylabel("KMeans group (hard)")
ax.set_title("Where each KMeans group's loans land in the mixture")
fig.colorbar(image, ax=ax, label="Share of the KMeans group")
plt.tight_layout()
plt.savefig(FOLDER + "kmeans_vs_gmm.png", dpi=150)
plt.close()

print("saved kmeans_choose_k.png, gmm_soft_assignments.png, kmeans_vs_gmm.png")
