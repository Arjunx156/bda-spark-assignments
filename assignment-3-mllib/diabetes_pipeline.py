"""Assignment 3: diabetes prediction with a Spark MLlib pipeline.

Run from the project root: docker compose run --rm a3
"""

import csv
import time
from pathlib import Path

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import DecisionTreeClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import Imputer, SQLTransformer, StandardScaler, VectorAssembler
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "diabetes.csv"
NEW_PATIENTS = HERE / "data" / "new_patients.csv"
MODEL_DIR = HERE / "models" / "best_model"
METRICS_CSV = HERE / "output" / "model_comparison.csv"
SEED = 42

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
# A zero is physiologically impossible in these columns; the dataset uses it for "not measured".
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
MODEL_INPUTS = [f"{c}_imp" if c in ZERO_MEANS_MISSING else c for c in FEATURES]

# pyspark.ml.functions.vector_to_array would need pandas; a UDF over 8 rows is simpler.
diabetes_probability = F.udf(lambda v: float(v[1]), DoubleType())

CLASSIFIERS = {
    "Logistic Regression": lambda: LogisticRegression(maxIter=100),
    "Decision Tree": lambda: DecisionTreeClassifier(maxDepth=5, seed=SEED),
    "Random Forest": lambda: RandomForestClassifier(numTrees=200, maxDepth=6, seed=SEED),
}


def heading(title: str) -> None:
    print(f"\n== {title} " + "=" * max(3, 70 - len(title)), flush=True)


def describe(spark: SparkSession, text: str) -> None:
    spark.sparkContext.setJobDescription(text)


def preprocessing() -> list:
    """Stages shared by every model: zero -> null, median imputation, feature vector, scaling."""
    as_null = ", ".join(f"CAST(NULLIF({c}, 0) AS DOUBLE) AS {c}_na" for c in ZERO_MEANS_MISSING)
    return [
        SQLTransformer(statement=f"SELECT *, {as_null} FROM __THIS__"),
        Imputer(
            strategy="median",
            inputCols=[f"{c}_na" for c in ZERO_MEANS_MISSING],
            outputCols=[f"{c}_imp" for c in ZERO_MEANS_MISSING],
        ),
        VectorAssembler(inputCols=MODEL_INPUTS, outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
    ]


def load(spark: SparkSession) -> DataFrame:
    heading("Tasks 1-2. Load the Pima Indians Diabetes dataset")
    describe(spark, "2: load CSV")
    # four partitions, so training runs as four parallel tasks instead of one
    df = spark.read.csv(str(DATA), header=True, inferSchema=True).repartition(4).cache()
    df.printSchema()
    print(f"{df.count()} patients x {len(df.columns)} columns. First five rows:")
    df.show(5)
    return df


def inspect(spark: SparkSession, df: DataFrame) -> None:
    heading("Task 3. Missing and invalid values")
    describe(spark, "3: missing and invalid values")
    print("Nulls per column:")
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).show()
    print("Zeros where zero is impossible, i.e. hidden missing values:")
    df.select([F.sum((F.col(c) == 0).cast("int")).alias(c) for c in ZERO_MEANS_MISSING]).show()
    negatives = df.filter(" OR ".join(f"{c} < 0" for c in df.columns)).count()
    print(f"Rows with a negative value: {negatives}")
    print("Summary statistics (note the minimum of 0 in the columns above):")
    df.summary("mean", "min", "50%", "max").show()

    total = df.count()
    print("Target class balance:")
    df.groupBy("Outcome").count().withColumn("percent", F.round(100 * F.col("count") / total, 1)).orderBy(
        "Outcome"
    ).show()
    print(f"Input features ({len(FEATURES)}): {', '.join(FEATURES)}")
    print("Target class: Outcome (1 = diabetic, 0 = not diabetic), used as the double column 'label'")
    print("Handling: zeros in the five columns become null and are filled with the training-set median.")


def mllib_format(spark: SparkSession, train: DataFrame) -> None:
    heading("Task 3. Converting to the MLlib format (features vector + label)")
    describe(spark, "3: fit preprocessing only")
    prep = Pipeline(stages=preprocessing()).fit(train)
    print("Medians learned from the training split (used to fill the missing values):")
    prep.stages[1].surrogateDF.show()
    prep.transform(train).select("raw_features", "features", "label").show(5, truncate=70)


def evaluate(predictions: DataFrame) -> dict:
    mc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricLabel=1.0)
    counts = {
        (r["label"], r["prediction"]): r["count"] for r in predictions.groupBy("label", "prediction").count().collect()
    }
    return {
        "accuracy": mc.setMetricName("accuracy").evaluate(predictions),
        "precision": mc.setMetricName("precisionByLabel").evaluate(predictions),
        "recall": mc.setMetricName("recallByLabel").evaluate(predictions),
        "f1": mc.setMetricName("fMeasureByLabel").evaluate(predictions),
        "weighted_f1": mc.setMetricName("f1").evaluate(predictions),
        "auc": BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(predictions),
        "tp": counts.get((1.0, 1.0), 0),
        "fp": counts.get((0.0, 1.0), 0),
        "tn": counts.get((0.0, 0.0), 0),
        "fn": counts.get((1.0, 0.0), 0),
    }


def train_and_compare(spark: SparkSession, data: DataFrame, train: DataFrame, test: DataFrame):
    heading("Tasks 4-8. Train, evaluate and compare three pipelines")
    print("Each pipeline: SQLTransformer (zero -> null) -> Imputer (median) -> VectorAssembler")
    print("               -> StandardScaler -> classifier\n")
    results, models = [], {}
    for name, make in CLASSIFIERS.items():
        describe(spark, f"7: train {name}")
        start = time.perf_counter()
        model = Pipeline(stages=[*preprocessing(), make()]).fit(train)
        fit_s = time.perf_counter() - start

        describe(spark, f"8: evaluate {name}")
        metrics = evaluate(model.transform(test))

        describe(spark, f"9: 5-fold cross-validation {name}")
        cv = CrossValidator(
            estimator=Pipeline(stages=[*preprocessing(), make()]),
            estimatorParamMaps=ParamGridBuilder().build(),
            evaluator=MulticlassClassificationEvaluator(
                labelCol="label", metricName="fMeasureByLabel", metricLabel=1.0
            ),
            numFolds=5,
            seed=SEED,
        ).fit(data)
        metrics.update(model=name, fit_seconds=fit_s, cv_f1=cv.avgMetrics[0], cv_f1_std=cv.stdMetrics[0])
        results.append(metrics)
        models[name] = model
        print(
            f"{name}: trained in {fit_s:.1f} s, confusion matrix on the test split "
            f"TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']}"
        )

    print("\nPerformance on the held-out test split (precision, recall and F1 are for the diabetic class):")
    print(
        f"  {'Model':20s} {'Accuracy':>8s} {'Precision':>9s} {'Recall':>7s} {'F1':>6s} {'AUC':>6s}"
        f"   {'5-fold CV F1':>15s}"
    )
    for r in results:
        print(
            f"  {r['model']:20s} {r['accuracy']:8.3f} {r['precision']:9.3f} {r['recall']:7.3f} {r['f1']:6.3f}"
            f" {r['auc']:6.3f}   {r['cv_f1']:7.3f} +/- {r['cv_f1_std']:.3f}"
        )

    METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "weighted_f1",
        "auc",
        "cv_f1",
        "cv_f1_std",
        "tp",
        "fp",
        "tn",
        "fn",
        "fit_seconds",
    ]
    with METRICS_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in results)
    print(f"Saved the comparison table to {METRICS_CSV.relative_to(HERE)}")
    return results, models


def pick_best(results: list) -> str:
    heading("Task 9. Best-performing model")
    best = max(results, key=lambda r: (r["cv_f1"], r["auc"]))
    print(
        f"Best model: {best['model']} (5-fold CV F1 {best['cv_f1']:.3f} +/- {best['cv_f1_std']:.3f}; "
        f"on the test split F1 {best['f1']:.3f}, recall {best['recall']:.3f}, AUC {best['auc']:.3f})"
    )
    print("Chosen on F1 for the diabetic class: in screening, a missed diabetic (false negative)")
    print("costs more than a false alarm, and F1 balances precision against recall on that class.")
    print("The F1 is averaged over five folds because one test split of ~150 patients moves")
    print("by several points with the luck of which patients land in it.")
    return best["model"]


def explain_models(models: dict) -> None:
    heading("What drives the predictions")
    importances = models["Random Forest"].stages[-1].featureImportances.toArray()
    coefficients = models["Logistic Regression"].stages[-1].coefficients.toArray()
    print(f"  {'Feature':26s} {'RF importance':>13s} {'LR coefficient':>15s}")
    for feature, imp, coef in sorted(zip(FEATURES, importances, coefficients, strict=True), key=lambda t: -t[1]):
        print(f"  {feature:26s} {imp:13.3f} {coef:15.3f}")
    print("LR coefficients are per standard deviation of the scaled feature; positive raises the odds of diabetes.")


def predict_new_patients(spark: SparkSession, best_name: str, models: dict) -> None:
    heading("Task 10. Predicting new patient records")
    describe(spark, "10: save, reload and predict")
    models[best_name].write().overwrite().save(str(MODEL_DIR))
    model = PipelineModel.load(str(MODEL_DIR))
    print(f"Saved the {best_name} pipeline to {MODEL_DIR.relative_to(HERE)} and loaded it back.")

    patients = spark.read.csv(str(NEW_PATIENTS), header=True, inferSchema=True)
    print("New patients (zeros are unmeasured values; the pipeline imputes them):")
    patients.show()
    model.transform(patients).select(
        "PatientID",
        "Glucose",
        "BMI",
        "Age",
        F.round(diabetes_probability("probability"), 3).alias("p_diabetes"),
        F.when(F.col("prediction") == 1.0, "Diabetic").otherwise("Not diabetic").alias("predicted_status"),
    ).show()


def main() -> None:
    spark = SparkSession.builder.appName("A3 Diabetes Prediction (MLlib)").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        df = load(spark)
        inspect(spark, df)

        data = df.withColumn("label", F.col("Outcome").cast("double"))
        train, test = data.randomSplit([0.8, 0.2], seed=SEED)
        train, test = train.cache(), test.cache()
        heading("Task 6. Train/test split")
        for name, part in (("train", train), ("test", test)):
            positives = part.filter("label = 1").count()
            print(
                f"  {name:5s} {part.count():4d} patients, {positives:3d} diabetic "
                f"({100 * positives / part.count():.1f}%), {part.rdd.getNumPartitions()} partition(s)"
            )

        mllib_format(spark, train)
        results, models = train_and_compare(spark, data, train, test)
        best = pick_best(results)
        explain_models(models)
        predict_new_patients(spark, best, models)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
