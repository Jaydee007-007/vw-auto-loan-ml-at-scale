from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler

spark = SparkSession.builder.appName("matrix").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

loans = spark.read.parquet("/scratch/YOUR_USER/vw_loans_one_row.parquet")

target = "originalInterestRatePercentage"
numeric_cols = ["obligorCreditScore", "originalLoanTerm", "ltv", "origination_month_index", "subvented"]
category_cols = ["vehicleNewUsedCode", "vehicleModelName", "obligorGeographicLocation"]

# Check the values before converting anything
loans.groupBy("subvented").count().show()
loans.groupBy("vehicleNewUsedCode").count().show()

# One number for origination year and month; subvented as 1.0 / 0.0
loans = loans.withColumn("origination_month_index", F.col("origination_year") * 12 + F.col("origination_month"))
loans = loans.withColumn("subvented", F.when(F.col("subvented").isin("1", "true"), 1.0)
                                       .when(F.col("subvented").isin("0", "false"), 0.0))

# Missing values in the columns we need
needed = numeric_cols + category_cols + [target]
loans.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in needed]).show(vertical=True)

rows_before = loans.count()
loans = loans.dropna(subset=needed)
print("rows before:", rows_before, "after dropping missing:", loans.count())

# Categories: StringIndexer then OneHotEncoder (dropLast=True is the default)
indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", stringOrderType="frequencyAsc") for c in category_cols]
encoder = OneHotEncoder(inputCols=[c + "_idx" for c in category_cols],
                        outputCols=[c + "_onehot" for c in category_cols])

# Numbers: StandardScaler on the numeric columns only
numeric_assembler = VectorAssembler(inputCols=numeric_cols, outputCol="numeric_raw")
scaler = StandardScaler(inputCol="numeric_raw", outputCol="numeric_scaled", withMean=True, withStd=True)
final_assembler = VectorAssembler(inputCols=["numeric_scaled"] + [c + "_onehot" for c in category_cols],
                                  outputCol="features")

pipeline = Pipeline(stages=indexers + [encoder, numeric_assembler, scaler, final_assembler])
model = pipeline.fit(loans)
matrix = model.transform(loans)

# What the pipeline learned
for name, indexer in zip(category_cols, model.stages[:3]):
    print(name, "categories:", len(indexer.labels), "dropped category:", indexer.labels[-1])
print("numeric columns:", numeric_cols)
print("means:", model.stages[4 + 1].mean)
print("std devs:", model.stages[4 + 1].std)
print("number of features:", len(matrix.first()["features"]))

matrix.select(target, "features", *numeric_cols).write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_loans_matrix_v2.parquet")
