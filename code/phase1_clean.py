import glob
import pyarrow.parquet as pq
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

# Block 1: start Spark, quiet logs, read from scratch
spark = SparkSession.builder.appName("clean").getOrCreate()
spark.sparkContext.setLogLevel("WARN")
DATA = "/scratch/YOUR_USER/vw_auto_loans"

# Block 2: keep the 302 loan-schema files and stack them
all_files = glob.glob(DATA + "/*/*ex102*.parquet")
files = []
for f in all_files:
    cols = pq.ParquetFile(f).schema.names
    if "originalInterestRatePercentage" in cols:
        files.append(f)
print("Total ex102 files:", len(all_files))
print("Loan-schema files used:", len(files))

dfs = []
for f in files:
    d = spark.read.parquet(f)
    d = d.select([F.col(c).cast("string").alias(c) for c in d.columns])
    dfs.append(d)
df = dfs[0]
for d in dfs[1:]:
    df = df.unionByName(d, allowMissingColumns=True)

# Block 3: convert the three date columns we use
def to_date_col(c, text_fmt):
    nanos = "date_add(DATE'1970-01-01', cast(try_cast(%s as bigint) div 86400000000000 as int))" % c
    text = "cast(try_to_timestamp(%s, '%s') as date)" % (c, text_fmt)
    return F.expr("coalesce(%s, %s)" % (nanos, text))

DATES = {"reportingPeriodBeginningDate": "MM-dd-yyyy",
         "reportingPeriodEndingDate": "MM-dd-yyyy",
         "originationDate": "MM/yyyy"}
for c, fmt in DATES.items():
    df = df.withColumn(c + "_d", to_date_col(c, fmt))

df = df.cache()
print("Row count:", df.count())
print("Column count (raw):", len(df.columns) - len(DATES))

checks = []
for c in DATES:
    checks += [F.sum(F.when(F.col(c).isNotNull() & F.col(c + "_d").isNull(), 1).otherwise(0)).alias(c + "_failed"),
               F.min(c + "_d").alias(c + "_min"),
               F.max(c + "_d").alias(c + "_max")]
df.select(checks).show(vertical=True, truncate=False)


# Block 4: convert number columns from text to numbers
NUMS = ["originalLoanAmount", "originalLoanTerm", "obligorCreditScore",
        "vehicleValueAmount", "paymentToIncomePercentage",
        "reportingPeriodBeginningLoanBalanceAmount",
        "originalInterestRatePercentage", "currentDelinquencyStatus"]
for c in NUMS:
    df = df.withColumn(c + "_n", F.expr("try_cast(%s as double)" % c))

checks = []
for c in NUMS:
    checks += [F.sum(F.when(F.col(c).isNotNull() & F.col(c + "_n").isNull(), 1).otherwise(0)).alias(c + "_failed"),
               F.min(c + "_n").alias(c + "_min"),
               F.max(c + "_n").alias(c + "_max")]
df.select(checks).show(vertical=True, truncate=False)

for c in ["subvented", "vehicleNewUsedCode", "vehicleTypeCode", "repossessedIndicator"]:
    df.groupBy(c).count().orderBy(F.desc("count")).show(10, truncate=False)


# Block 4b: closer look at payment-to-income, vehicle value, and loan-to-value
pti, vv = "paymentToIncomePercentage_n", "vehicleValueAmount_n"
df = df.withColumn("ltv", F.col("originalLoanAmount_n") / F.col(vv))
probs = [0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999]
print("Percentiles:", probs)
for c in [pti, vv, "ltv"]:
    print(c, df.approxQuantile(c, probs, 0.001))

df.select(
    F.sum(F.when(F.col(pti) > 1, 1).otherwise(0)).alias("pti_over_1"),
    F.sum(F.when(F.col(pti) > 100, 1).otherwise(0)).alias("pti_over_100"),
    F.sum(F.when(F.col(vv) < 1000, 1).otherwise(0)).alias("value_under_1000"),
    F.sum(F.when(F.col("ltv") > 2, 1).otherwise(0)).alias("ltv_over_2"),
    F.countDistinct("adsh").alias("filings"),
    F.countDistinct(F.when(F.col(pti) > 1, F.col("adsh"))).alias("filings_with_pti_over_1"),
).show(vertical=True)


# Block 4c: are the large payment-to-income values percents written differently?
bands = {"1_to_100": (F.col(pti) > 1) & (F.col(pti) <= 100),
         "over_100": F.col(pti) > 100}
for name, cond in bands.items():
    sub = df.filter(cond)
    print("PTI band", name, "| rows:", sub.count(),
          "| loans:", sub.select("assetNumber").distinct().count())
    print("  percentiles [1%, 25%, 50%, 75%, 99%]:",
          sub.approxQuantile(pti, [0.01, 0.25, 0.5, 0.75, 0.99], 0.001))


# Block 5: blank out impossible values and remove duplicate loan-months
df.select(
    F.sum(F.when(F.col(pti) > 1, 1).otherwise(0)).alias("pti_blanked"),
    F.sum(F.when(F.col(vv) < 1000, 1).otherwise(0)).alias("vehicle_value_blanked"),
    F.sum(F.when(F.col("vehicleTypeCode").isNull() | ~F.col("vehicleTypeCode").isin("1", "3"), 1).otherwise(0)).alias("vehicle_type_grouped"),
).show(vertical=True)

df = df.withColumn(pti, F.when(F.col(pti) <= 1, F.col(pti)))
df = df.withColumn(vv, F.when(F.col(vv) >= 1000, F.col(vv)))
df = df.withColumn("ltv", F.col("originalLoanAmount_n") / F.col(vv))
df = df.withColumn("vehicleType_c", F.when(F.col("vehicleTypeCode").isin("1", "3"), F.col("vehicleTypeCode")).otherwise("other_unknown"))

df = df.withColumn("m", F.year("reportingPeriodEndingDate_d") * 12 + F.month("reportingPeriodEndingDate_d"))
n_before = df.count()
clean = df.dropDuplicates(["assetNumber", "m"]).cache()
n_after = clean.count()
print("Rows before dedup:", n_before, "| after:", n_after, "| removed:", n_before - n_after)
df.unpersist()
df = clean

# Block 6: missing values in the columns the models will use
model_cols = ([c + "_d" for c in DATES] + [c + "_n" for c in NUMS] +
              ["ltv", "subvented", "vehicleNewUsedCode", "vehicleType_c", "repossessedIndicator",
               "vehicleManufacturerName", "vehicleModelName", "obligorGeographicLocation"])
total = df.count()
nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in model_cols]).first().asDict()
print("Missing values (rows after dedup:", total, ")")
for c in model_cols:
    print("  %-48s %10d  %6.2f%%" % (c, nulls[c], 100.0 * nulls[c] / total))


# Block 6b: where payment-to-income is missing, and why delinquency status is missing
df.groupBy(F.year("originationDate_d").alias("orig_year")).agg(
    F.count("*").alias("rows"),
    F.sum(F.col(pti).isNull().cast("int")).alias("pti_missing"),
).withColumn("pct_missing", F.round(100 * F.col("pti_missing") / F.col("rows"), 2)
).orderBy("orig_year").show(20)

bal = "reportingPeriodBeginningLoanBalanceAmount_n"
df.filter(F.col("currentDelinquencyStatus_n").isNull()).select(
    F.count("*").alias("status_missing"),
    F.sum((F.col(bal) == 0).cast("int")).alias("balance_zero_paid_off"),
    F.sum((F.col(bal) > 0).cast("int")).alias("balance_above_zero"),
).show(vertical=True)


# Block 7: drop rows with no vehicle value, keep the columns we need, save as Parquet
before = df.count()
df = df.filter(F.col(vv).isNotNull())
print("Rows dropped for missing vehicle value:", before - df.count())

final = df.select(
    "assetNumber", "adsh", F.col("m").alias("month_index"),
    *[F.col(c + "_d").alias(c) for c in DATES],
    *[F.col(c + "_n").alias(c) for c in NUMS],
    "ltv", "subvented", "vehicleNewUsedCode", F.col("vehicleType_c").alias("vehicleTypeCode"),
    "repossessedIndicator", "vehicleManufacturerName", "vehicleModelName", "obligorGeographicLocation")

OUT = "/scratch/YOUR_USER/vw_loans_clean.parquet"
final.repartition(32).write.mode("overwrite").parquet(OUT)
back = spark.read.parquet(OUT)
print("Saved to", OUT, "| rows:", back.count(), "| columns:", len(back.columns))
back.printSchema()
