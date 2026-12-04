"""Assignment 2: sales analytics and business intelligence on Spark DataFrames.

Run from the project root: docker compose run --rm a2
"""

import io
import operator
import time
from contextlib import redirect_stdout
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType, IntegerType, StringType, StructField, StructType

DATA = Path(__file__).resolve().parent / "data" / "sales_transactions.csv"
CATEGORIES = ["Electronics", "Home & Kitchen", "Clothing", "Groceries", "Sports"]
BIG_BILL = 10_000  # rupees
SCALE = 200  # copies of the clean data used for the RDD vs DataFrame timing

FIELDS = [
    StructField("transaction_id", StringType()),
    StructField("product_name", StringType()),
    StructField("category", StringType()),
    StructField("store_location", StringType()),
    StructField("quantity_sold", IntegerType()),
    StructField("unit_price", DoubleType()),
    StructField("transaction_date", DateType()),
]
SCHEMA = StructType(FIELDS)
# PERMISSIVE mode puts any line it cannot parse into this extra column instead of failing.
SCHEMA_WITH_CORRUPT = StructType([*FIELDS, StructField("_corrupt_record", StringType())])


def heading(title: str) -> None:
    print(f"\n== {title} " + "=" * max(3, 70 - len(title)), flush=True)


def describe(spark: SparkSession, text: str) -> None:
    """Names the next jobs in the Spark UI."""
    spark.sparkContext.setJobDescription(text)


def up_to(text: str, marker: str) -> str:
    """Keeps the lines of a plan up to the first one containing marker; the rest is cache internals."""
    lines = text.splitlines()
    end = next((i for i, line in enumerate(lines) if marker in line), len(lines) - 1)
    return "\n".join(lines[: end + 1])


def show(df: DataFrame, money: tuple[str, ...] = (), n: int = 20) -> None:
    """Prints a DataFrame with rupee columns as 1,234,567.89."""
    cols = [F.format_number(F.col(f"`{c}`"), 2).alias(c) if c in money else F.col(f"`{c}`") for c in df.columns]
    df.select(cols).show(n, truncate=30)


def load(spark: SparkSession) -> DataFrame:
    heading("Tasks 1-2. Load the CSV into a DataFrame")
    describe(spark, "2: load and cache the raw CSV")
    raw = (
        spark.read.option("header", True)
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", "_corrupt_record")
        .option("dateFormat", "yyyy-MM-dd")
        .schema(SCHEMA_WITH_CORRUPT)
        .csv(str(DATA))
        .cache()
    )
    print(f"Loaded {raw.count()} rows from {DATA.name} with an explicit schema")
    return raw


def inspect(spark: SparkSession, raw: DataFrame) -> None:
    heading("Task 3a. Schema and structure")
    describe(spark, "3a: schema and structure")
    raw.printSchema()
    print(f"{raw.count()} rows x {len(FIELDS)} columns. First five rows:")
    raw.drop("_corrupt_record").show(5, truncate=30)
    print("Summary of the numeric columns:")
    raw.select("quantity_sold", "unit_price").summary("count", "mean", "stddev", "min", "max").show()

    heading("Task 3b. Missing and invalid values")
    describe(spark, "3b: missing and invalid values")
    print("Nulls per column (blank in the file, or a value that failed to parse):")
    raw.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in SCHEMA.fieldNames()]).show()

    print("Rule violations:")
    raw.select(
        F.sum(F.col("_corrupt_record").isNotNull().cast("int")).alias("unparseable_rows"),
        F.sum((F.col("quantity_sold") <= 0).cast("int")).alias("quantity_not_positive"),
        F.sum((F.col("unit_price") <= 0).cast("int")).alias("price_not_positive"),
        F.sum((~F.col("category").isin(CATEGORIES)).cast("int")).alias("unknown_category"),
        (F.count("*") - F.countDistinct("transaction_id")).alias("duplicate_ids"),
    ).show()

    print("Unparseable rows, kept by PERMISSIVE mode with the raw line in _corrupt_record:")
    raw.filter(F.col("_corrupt_record").isNotNull()).select(
        "transaction_id", "unit_price", "transaction_date", "_corrupt_record"
    ).show(truncate=False)
    print("Examples of other invalid rows:")
    raw.filter(
        (F.col("quantity_sold") <= 0) | ~F.col("category").isin(CATEGORIES) | F.col("product_name").isNull()
    ).drop("_corrupt_record").show(8, truncate=30)


def clean(spark: SparkSession, raw: DataFrame) -> DataFrame:
    heading("Cleaning")
    describe(spark, "3b: clean and cache")
    # lower-case typos such as "groceries" map back to the catalogue name
    canonical = F.create_map(*[x for c in CATEGORIES for x in (F.lit(c.lower()), F.lit(c))])
    steps = [
        (
            "fix category case",
            lambda df: df.withColumn("category", F.coalesce(canonical[F.lower(F.trim("category"))], F.col("category"))),
        ),
        ("drop unparseable rows", lambda df: df.filter(F.col("_corrupt_record").isNull())),
        (
            "drop rows with blanks",
            lambda df: df.dropna(
                subset=["product_name", "store_location", "quantity_sold", "unit_price", "transaction_date"]
            ),
        ),
        ("drop quantity or price <= 0", lambda df: df.filter((F.col("quantity_sold") > 0) & (F.col("unit_price") > 0))),
        ("drop duplicate transaction_id", lambda df: df.dropDuplicates(["transaction_id"])),
    ]
    df, before = raw, raw.count()
    for label, step in steps:
        df = step(df)
        after = df.count()
        print(f"  {label:32s} {before:5d} -> {after:5d}")
        before = after
    sales = (
        df.drop("_corrupt_record")
        .withColumn("total_sales", F.round(F.col("quantity_sold") * F.col("unit_price"), 2))
        .cache()
    )
    print(f"Clean rows: {sales.count()} of {raw.count()}")
    return sales


def analyse(spark: SparkSession, sales: DataFrame) -> None:
    heading("Task 3c. Total sales amount per transaction")
    describe(spark, "3c: total_sales = quantity x unit price")
    show(
        sales.select("transaction_id", "product_name", "quantity_sold", "unit_price", "total_sales"),
        money=("unit_price", "total_sales"),
        n=8,
    )

    heading("Task 3d. Revenue by product category")
    describe(spark, "3d: revenue by category")
    show(
        sales.groupBy("category")
        .agg(
            F.sum("total_sales").alias("revenue"),
            F.count("*").alias("transactions"),
            F.sum("quantity_sold").alias("units_sold"),
            F.avg("total_sales").alias("avg_bill"),
        )
        .orderBy(F.desc("revenue")),
        money=("revenue", "avg_bill"),
    )

    heading("Task 3e. Top five best-selling products")
    describe(spark, "3e: top five products")
    products = sales.groupBy("product_name", "category").agg(
        F.sum("quantity_sold").alias("units_sold"), F.sum("total_sales").alias("revenue")
    )
    print("By units sold:")
    show(products.orderBy(F.desc("units_sold"), F.desc("revenue")).limit(5), money=("revenue",))
    print("By revenue, for comparison:")
    show(products.orderBy(F.desc("revenue")).limit(5), money=("revenue",))

    heading("Task 3f. Revenue by store location")
    describe(spark, "3f: revenue by location")
    total = sales.agg(F.sum("total_sales")).first()[0]
    show(
        sales.groupBy("store_location")
        .agg(
            F.sum("total_sales").alias("revenue"),
            F.count("*").alias("transactions"),
            F.avg("total_sales").alias("avg_bill"),
        )
        .withColumn("share_pct", F.round(100 * F.col("revenue") / F.lit(total), 1))
        .orderBy(F.desc("revenue")),
        money=("revenue", "avg_bill"),
    )
    print(f"Total revenue across all stores: ₹{total:,.2f}")

    heading("Task 3g. Transactions above ₹10,000")
    describe(spark, "3g: bills above 10,000")
    big = sales.filter(F.col("total_sales") > BIG_BILL)
    print(f"{big.count()} of {sales.count()} transactions exceed ₹{BIG_BILL:,}. The ten largest:")
    show(
        big.orderBy(F.desc("total_sales")).select(
            "transaction_id",
            "product_name",
            "store_location",
            "quantity_sold",
            "unit_price",
            "total_sales",
            "transaction_date",
        ),
        money=("unit_price", "total_sales"),
        n=10,
    )
    print("Where the large bills come from:")
    big.groupBy("category").count().orderBy(F.desc("count")).show()


def group_aggregate_sort_filter(spark: SparkSession, sales: DataFrame) -> None:
    heading("Task 4. Grouping, aggregation, sorting and filtering")
    describe(spark, "4a: store x category pivot")
    print("Revenue (₹) by store and category, one pivot:")
    show(
        sales.groupBy("store_location")
        .pivot("category", CATEGORIES)
        .agg(F.sum("total_sales"))
        .orderBy("store_location"),
        money=tuple(CATEGORIES),
    )

    describe(spark, "4b: monthly revenue")
    print("Monthly revenue, sorted by month:")
    show(
        sales.groupBy(F.date_format("transaction_date", "yyyy-MM").alias("month"))
        .agg(F.sum("total_sales").alias("revenue"), F.count("*").alias("transactions"))
        .orderBy("month"),
        money=("revenue",),
    )

    describe(spark, "4c: products above 25 lakh (HAVING)")
    print("Products with revenue above ₹25,00,000, highest first (a HAVING-style filter on an aggregate):")
    show(
        sales.groupBy("product_name")
        .agg(F.sum("total_sales").alias("revenue"), F.sum("quantity_sold").alias("units_sold"))
        .filter(F.col("revenue") > 2_500_000)
        .orderBy(F.desc("revenue")),
        money=("revenue",),
    )

    describe(spark, "4d: top category per store (window rank)")
    print("Strongest category in each store, ranked with a window function:")
    per_store = Window.partitionBy("store_location").orderBy(F.desc("revenue"))
    show(
        sales.groupBy("store_location", "category")
        .agg(F.sum("total_sales").alias("revenue"))
        .withColumn("rank", F.rank().over(per_store))
        .filter(F.col("rank") <= 2)
        .orderBy("store_location", "rank"),
        money=("revenue",),
    )


def compare_rdd_dataframe(spark: SparkSession, sales: DataFrame) -> None:
    heading("Task 5. RDD vs DataFrame")
    print("Representation:")
    print(f"  RDD element    : {sales.rdd.first()}")
    print(f"  DataFrame row  : schema {sales.schema.simpleString()}")

    describe(spark, "5: revenue per category, RDD API")
    by_rdd = dict(sales.rdd.map(lambda r: (r.category, r.total_sales)).reduceByKey(operator.add).collect())
    describe(spark, "5: revenue per category, DataFrame API")
    by_df = {
        r["category"]: r["revenue"]
        for r in sales.groupBy("category").agg(F.sum("total_sales").alias("revenue")).collect()
    }
    agree = by_rdd.keys() == by_df.keys() and all(abs(by_rdd[k] - by_df[k]) < 0.01 for k in by_df)
    print(f"Same question both ways (revenue per category). Results agree: {agree}")

    print("\nRDD lineage: opaque Python functions, run exactly as written:")
    lineage = sales.rdd.map(lambda r: (r.category, r.total_sales)).reduceByKey(operator.add).toDebugString()
    print(up_to(lineage.decode(), "SQLExecutionRDD") + "\n    ... (the cached DataFrame that feeds the RDD)")
    print("\nDataFrame physical plan: Catalyst knows every column and operator, so it can optimise:")
    with redirect_stdout(io.StringIO()) as plan:
        sales.groupBy("category").agg(F.sum("total_sales")).explain()
    print(up_to(plan.getvalue(), "InMemoryRelation") + "\n    ... (the cached clean data)")

    describe(spark, f"5: build {SCALE}x copy for timing")
    big = sales.select("category", "total_sales").crossJoin(F.broadcast(spark.range(SCALE))).drop("id").cache()
    rows = big.count()

    def best_of_three(label: str, action) -> float:
        describe(spark, f"5: timing, {label}")
        times = []
        for _ in range(3):
            start = time.perf_counter()
            action()
            times.append(time.perf_counter() - start)
        return min(times)

    rdd_s = best_of_three("RDD", lambda: big.rdd.map(lambda r: (r[0], r[1])).reduceByKey(operator.add).collect())
    df_s = best_of_three("DataFrame", lambda: big.groupBy("category").agg(F.sum("total_sales")).collect())

    print(f"\nRevenue per category over {rows:,} cached rows, best of three runs:")
    print(f"  {'':24s} {'RDD':>12s} {'DataFrame':>12s}")
    print(f"  {'time (s)':24s} {rdd_s:12.2f} {df_s:12.2f}")
    print(f"  DataFrame was {rdd_s / df_s:.1f}x faster. The RDD path ships every row to Python workers")
    print("  and back; the DataFrame aggregates inside the JVM on Tungsten's binary rows with generated code.")
    big.unpersist()


def lazy_evaluation_and_optimizer(spark: SparkSession) -> None:
    heading("Task 7. Lazy evaluation and query optimisation")
    sc = spark.sparkContext
    sc.setJobGroup("lazy-demo", "7: lazy evaluation demo")
    start = time.perf_counter()
    query = (
        spark.read.option("header", True)
        .schema(SCHEMA)
        .csv(str(DATA))
        .withColumn("total_sales", F.col("quantity_sold") * F.col("unit_price"))
        .filter(F.col("store_location") == "Kochi")
        .select("product_name", "category", "quantity_sold", "total_sales")
        .filter(F.col("quantity_sold") > 1)
        .filter(F.col("total_sales") > F.lit(1000) * 5)
    )
    define_ms = (time.perf_counter() - start) * 1000
    time.sleep(1)  # the status tracker is fed by an asynchronous listener
    print(f"Built read -> withColumn -> filter -> select -> filter -> filter in {define_ms:.0f} ms.")
    print(f"Jobs run so far: {len(sc.statusTracker().getJobIdsForGroup('lazy-demo'))} (only a plan exists)")

    print("\nThe plan Spark will run, from what we wrote to what it executes:")
    query.explain(mode="extended")

    start = time.perf_counter()
    rows = query.count()
    action_ms = (time.perf_counter() - start) * 1000
    time.sleep(1)
    jobs = len(sc.statusTracker().getJobIdsForGroup("lazy-demo"))
    print(f"count() is an action: it returned {rows} rows in {action_ms:.0f} ms and ran {jobs} job(s).")


def main() -> None:
    spark = (
        SparkSession.builder.appName("A2 Sales Analytics (DataFrame)")
        .config("spark.sql.shuffle.partitions", "8")  # 200 is far too many for 5,000 rows
        .config("spark.sql.legacy.timeParserPolicy", "CORRECTED")  # impossible dates become null
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        raw = load(spark)
        inspect(spark, raw)
        sales = clean(spark, raw)
        analyse(spark, sales)
        group_aggregate_sort_filter(spark, sales)
        compare_rdd_dataframe(spark, sales)
        lazy_evaluation_and_optimizer(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
