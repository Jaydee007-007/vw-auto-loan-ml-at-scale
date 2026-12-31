from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, Imputer, VectorAssembler, StandardScaler

spark = SparkSession.builder.appName("table").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

data = spark.read.parquet("/scratch/YOUR_USER/vw_loans_label.parquet")

# Loan age in months: reporting month minus origination month
data = data.withColumn("loan_age", F.col("month_index") - (F.year("originationDate") * 12 + F.month("originationDate")))
data = data.withColumn("label", F.col("will_default").cast("double"))

numeric_cols = ["obligorCreditScore", "originalLoanTerm", "ltv", "paymentToIncomePercentage",
                "reportingPeriodBeginningLoanBalanceAmount", "loan_age"]
category_col = "vehicleNewUsedCode"

# Missing values in the feature columns
needed = numeric_cols + [category_col]
data.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in needed]).show(vertical=True)

# Payment-to-income is filled with the median below; rows missing any other feature are dropped
rows_before = data.count()
other_cols = [c for c in needed if c != "paymentToIncomePercentage"]
data = data.dropna(subset=other_cols)
print("rows before:", rows_before, "after dropping other missing:", data.count())

# Stratified 80/20 train/test split, built with sampleBy on loans
# so that all months of a loan stay on the same side.
# One row per loan: 1 if the loan ever defaults, 0 if it never does.
all_loans = data.groupBy("assetNumber").agg(F.max("label").alias("ever_default")).localCheckpoint()
train_loans = all_loans.sampleBy("ever_default", {0.0: 0.8, 1.0: 0.8}, seed=5644).localCheckpoint()
test_loans = all_loans.join(train_loans, "assetNumber", "left_anti")
train = data.join(train_loans.select("assetNumber"), "assetNumber")
test = data.join(test_loans.select("assetNumber"), "assetNumber").cache()
# Cross-validation folds by loan (CrossValidator itself cannot stratify)
train = train.withColumn("fold", F.pmod(F.hash("assetNumber"), F.lit(3))).cache()
print("Share of loans that ever default, train:",
      train_loans.agg(F.avg("ever_default")).first()[0],
      "test:", test_loans.agg(F.avg("ever_default")).first()[0])

for name, part in [("train", train), ("test", test)]:
    rows = part.count()
    loans = part.select("assetNumber").distinct().count()
    defaults = part.filter(F.col("label") == 1.0).count()
    print(name, "rows:", rows, "loans:", loans, "defaults:", defaults, "default rate:", defaults / rows)
shared = train.select("assetNumber").distinct().intersect(test.select("assetNumber").distinct()).count()
print("loans in both train and test:", shared)

# Preprocessing, fit on the training loans only
indexer = StringIndexer(inputCol=category_col, outputCol="newused_idx", stringOrderType="frequencyAsc")
encoder = OneHotEncoder(inputCols=["newused_idx"], outputCols=["newused_onehot"])
imputer = Imputer(inputCols=["paymentToIncomePercentage"], outputCols=["pti_imputed"], strategy="median")
model_numeric = ["obligorCreditScore", "originalLoanTerm", "ltv", "pti_imputed",
                 "reportingPeriodBeginningLoanBalanceAmount", "loan_age"]
numeric_assembler = VectorAssembler(inputCols=model_numeric, outputCol="numeric_raw")
scaler = StandardScaler(inputCol="numeric_raw", outputCol="numeric_scaled", withMean=True, withStd=True)
final_assembler = VectorAssembler(inputCols=["numeric_scaled", "newused_onehot"], outputCol="features")
pipeline = Pipeline(stages=[indexer, encoder, imputer, numeric_assembler, scaler, final_assembler])
model = pipeline.fit(train)

print("new/used categories:", model.stages[0].labels, "(the last one is left out as the baseline)")
print("median used for payment-to-income:")
model.stages[2].surrogateDF.show()
print("numeric columns:", model_numeric)
print("means:", model.stages[4].mean)
print("std devs:", model.stages[4].std)

# Class weight for the default class, from the training loans
n_default = train.filter(F.col("label") == 1.0).count()
n_ok = train.count() - n_default
class_weight = n_ok / n_default
print("class weight for defaults (zeros per default):", class_weight)

train_out = model.transform(train).withColumn("weight", F.when(F.col("label") == 1.0, class_weight).otherwise(1.0))
test_out = model.transform(test)
print("number of features:", len(train_out.first()["features"]))

train_out.select("assetNumber", "label", "weight", "fold", "features").write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_cls_train.parquet")
test_out.select("assetNumber", "label", "features").write.mode("overwrite").parquet("/scratch/YOUR_USER/vw_cls_test.parquet")
