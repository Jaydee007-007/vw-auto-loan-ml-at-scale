import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation
from pyspark.mllib.linalg import Vectors
from pyspark.mllib.linalg.distributed import RowMatrix

spark = SparkSession.builder.appName("outliers").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

matrix = spark.read.parquet("/scratch/YOUR_USER/vw_loans_matrix_v2.parquet")
matrix.cache()
total = matrix.count()
print("rows:", total)

# Outliers: Mahalanobis distance on the four continuous columns
continuous = ["obligorCreditScore", "originalLoanTerm", "ltv", "origination_month_index"]
vectors = VectorAssembler(inputCols=continuous, outputCol="vec").transform(matrix)
rows = vectors.select("vec").rdd.map(lambda row: Vectors.fromML(row[0]))
row_matrix = RowMatrix(rows)
means = row_matrix.computeColumnSummaryStatistics().mean()
inverse = np.linalg.inv(row_matrix.computeCovariance().toArray())

# Squared distance written as a Spark column, so it runs on the full data
distance_squared = F.lit(0.0)
for i in range(len(continuous)):
    for j in range(len(continuous)):
        left = F.col(continuous[i]) - float(means[i])
        right = F.col(continuous[j]) - float(means[j])
        distance_squared = distance_squared + float(inverse[i][j]) * left * right

scored = matrix.withColumn("distance_squared", distance_squared)
cutoff = 18.47  # chi-square, 4 degrees of freedom, 99.9th percentile
flagged = scored.filter(F.col("distance_squared") > cutoff)
flagged_count = flagged.count()
print("flagged as outliers:", flagged_count, "share:", flagged_count / total)

print("averages, flagged rows:")
flagged.select([F.mean(c).alias(c) for c in continuous]).show()
print("averages, all rows:")
matrix.select([F.mean(c).alias(c) for c in continuous]).show()
print("largest distances:")
scored.orderBy(F.col("distance_squared").desc()).select(*continuous, "distance_squared").show(5)

# Covariance and correlation of the numeric columns, plus the interest rate
heatmap_cols = continuous + ["subvented", "originalInterestRatePercentage"]
heatmap_vec = VectorAssembler(inputCols=heatmap_cols, outputCol="vec").transform(matrix).select("vec")
correlation = Correlation.corr(heatmap_vec, "vec", "pearson").head()[0].toArray()
heatmap_rows = heatmap_vec.rdd.map(lambda row: Vectors.fromML(row[0]))
covariance = RowMatrix(heatmap_rows).computeCovariance().toArray()
print("correlation:")
print(np.round(correlation, 3))
print("covariance:")
print(np.round(covariance, 4))

def draw_heatmap(values, title, filename, limit):
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(values, cmap="coolwarm", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(heatmap_cols)))
    ax.set_yticks(range(len(heatmap_cols)))
    ax.set_xticklabels(heatmap_cols, rotation=45, ha="right")
    ax.set_yticklabels(heatmap_cols)
    for i in range(len(heatmap_cols)):
        for j in range(len(heatmap_cols)):
            ax.text(j, i, f"{values[i][j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(title)
    fig.colorbar(image)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)

draw_heatmap(correlation, "Pearson correlation, 508,100 loans", "/scratch/YOUR_USER/heatmap_correlation.png", 1.0)
draw_heatmap(covariance, "Covariance, 508,100 loans", "/scratch/YOUR_USER/heatmap_covariance.png", float(np.abs(covariance).max()))
