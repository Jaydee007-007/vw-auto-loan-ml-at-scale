import numpy as np
from pyspark.sql import SparkSession
from pyspark.ml.feature import PCA, StringIndexer
from pyspark.ml.stat import Correlation
from pyspark.mllib.linalg import Vectors
from pyspark.mllib.linalg.distributed import RowMatrix

spark = SparkSession.builder.appName("diag").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

matrix = spark.read.parquet("/scratch/YOUR_USER/vw_loans_matrix_v2.parquet")
matrix.cache()
print("rows:", matrix.count())

# Feature names, in the same order as the features vector
loans = spark.read.parquet("/scratch/YOUR_USER/vw_loans_one_row.parquet")
names = ["obligorCreditScore", "originalLoanTerm", "ltv", "origination_month_index", "subvented"]
for c in ["vehicleNewUsedCode", "vehicleModelName", "obligorGeographicLocation"]:
    labels = StringIndexer(inputCol=c, outputCol="idx", stringOrderType="frequencyAsc").fit(loans).labels
    names += [c + "=" + label for label in labels[:-1]]
print("feature names:", len(names))

# PCA: share of variance each component explains
pca = PCA(k=len(names), inputCol="features", outputCol="pca").fit(matrix)
share = pca.explainedVariance.toArray()
total = np.cumsum(share)
print("first 5 components:", np.round(share[:5], 4))
print("components for 90% of variance:", int(np.argmax(total >= 0.90)) + 1)
print("components for 95% of variance:", int(np.argmax(total >= 0.95)) + 1)
print("components for 99% of variance:", int(np.argmax(total >= 0.99)) + 1)

# SVD on the distributed matrix; condition number = largest / smallest singular value
rows = matrix.select("features").rdd.map(lambda row: Vectors.fromML(row[0]))
svd = RowMatrix(rows).computeSVD(len(names), computeU=False)
sing = svd.s.toArray()
print("largest singular value:", sing[0])
print("smallest singular value:", sing[-1])
print("condition number:", sing[0] / sing[-1])

# VIF from the correlation matrix: the diagonal of its inverse
corr = Correlation.corr(matrix, "features", "pearson").head()[0].toArray()
vif = np.diag(np.linalg.inv(corr))
order = np.argsort(vif)[::-1]
print("top 10 VIF:")
for i in order[:10]:
    print("  ", names[i], round(vif[i], 2))
print("features with VIF above 10:", int((vif > 10).sum()))
print("features with VIF above 5:", int((vif > 5).sum()))


# Condition number with every column on the same scale, and the rarest groups
eig = np.linalg.eigvalsh(corr)
print("smallest and largest eigenvalue of the correlation matrix:", eig.min(), eig.max())
print("condition number of the standardized matrix:", (eig.max() / eig.min()) ** 0.5)
for c in ["vehicleModelName", "obligorGeographicLocation"]:
    print("smallest groups in", c)
    loans.groupBy(c).count().orderBy("count").show(3)
