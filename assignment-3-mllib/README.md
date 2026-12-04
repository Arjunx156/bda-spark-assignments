# Assignment 3: Healthcare Disease Prediction Using Apache Spark MLlib

A Spark MLlib pipeline that predicts whether a patient is likely to have diabetes from eight medical measurements. Three classifiers are trained and compared, the best is saved, reloaded and used on new patients. The code is [diabetes_pipeline.py](diabetes_pipeline.py), the full console output is [output/run_output.txt](output/run_output.txt), and the comparison table is [output/model_comparison.csv](output/model_comparison.csv).

Run from the repository root: `docker compose run --rm a3`

---

**Task 1. Obtain a publicly available diabetes prediction dataset.**

[data/diabetes.csv](data/diabetes.csv) is the Pima Indians Diabetes Dataset: 768 women of Pima Indian heritage, aged 21 and over, collected by the US National Institute of Diabetes and Digestive and Kidney Diseases and first studied by Smith et al. [1]. It was downloaded from https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv (24 KB, SHA-256 `698c203a…6257a72`).

**Task 2. Load the dataset into a Spark DataFrame.**

`spark.read.csv(path, header=True, inferSchema=True)` gives 768 rows and 9 columns: seven integer columns, `BMI` and `DiabetesPedigreeFunction` as doubles, and the integer target `Outcome`. The DataFrame is repartitioned into four partitions so every training step runs as four parallel tasks.

**Task 3. Perform data preprocessing.**

*Missing or invalid values.* No cell is null and no value is negative, but the data hides its missing values as zeros. A living patient cannot have zero glucose, blood pressure, skin thickness, insulin or BMI:

| Column | Zeros | Share |
|---|---:|---:|
| Glucose | 5 | 0.7% |
| BloodPressure | 35 | 4.6% |
| SkinThickness | 227 | 29.6% |
| Insulin | 374 | 48.7% |
| BMI | 11 | 1.4% |

*Handling them.* Dropping these rows would throw away almost half the data, so the pipeline turns each impossible zero into a null and fills it with the median of that column. Medians resist the long right tail of insulin better than means do. The medians are learned from the training split only, so no information leaks from the test set: glucose 117, blood pressure 72, skin thickness 29, insulin 126 and BMI 32.0.

*Features and target.* The eight input features are Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction and Age. The target class is `Outcome` (1 = diabetic, 0 = not diabetic), with 500 non-diabetic (65.1%) and 268 diabetic (34.9%) patients.

*MLlib format.* MLlib estimators expect a single vector column of features and a double `label` column. `VectorAssembler` builds the vector, `StandardScaler` rescales every feature to mean 0 and standard deviation 1, and `Outcome` is cast to the double `label`:

```
+-------------------------------------------+----------------------------------------------------------------------+-----+
|                               raw_features|                                                              features|label|
+-------------------------------------------+----------------------------------------------------------------------+-----+
| [0.0,67.0,76.0,29.0,126.0,45.3,0.194,46.0]|[-1.162383309914182,-1.7982986135410812,0.31125473630783,-0.0161844...|  0.0|
|  [0.0,78.0,88.0,29.0,40.0,36.9,0.434,21.0]|[-1.162383309914182,-1.4425883250827476,1.3022535281186167,-0.01618...|  0.0|
```

The first patient's file row reads `0,67,76,0,0,45.3,...`: the missing skin thickness and insulin already show as 29.0 and 126.0, the training medians.

**Task 4. Construct a machine learning pipeline.**

Every model shares the same five-stage `Pipeline`, so preprocessing is fitted on training data alone and applied identically to test data and to new patients:

```
SQLTransformer   zero -> null in the five measurement columns
Imputer          median imputation (fitted on the training split)
VectorAssembler  eight columns -> one feature vector
StandardScaler   mean 0, standard deviation 1
Classifier       Logistic Regression / Decision Tree / Random Forest
```

Model evaluation uses `MulticlassClassificationEvaluator` for accuracy, precision, recall and F1, and `BinaryClassificationEvaluator` for the area under the ROC curve.

**Task 5. Implement at least three MLlib classification algorithms.**

| Model | Settings |
|---|---|
| `LogisticRegression` | `maxIter=100` |
| `DecisionTreeClassifier` | `maxDepth=5` |
| `RandomForestClassifier` | `numTrees=200`, `maxDepth=6` |

**Task 6. Split the dataset into training and testing subsets.**

`randomSplit([0.8, 0.2], seed=42)` gave 619 training patients (223 diabetic, 36.0%) and 149 test patients (45 diabetic, 30.2%). The fixed seed makes the split reproducible.

**Tasks 7 and 8. Train and evaluate all three models, and compare accuracy, precision, recall and F1.**

Precision, recall and F1 below are for the diabetic class, the one that matters in screening. Each model was also scored with 5-fold cross-validation on all 768 patients, because a test split of 149 patients moves by several points depending on who lands in it.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | 5-fold CV F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.779 | 0.658 | 0.556 | 0.602 | 0.814 | **0.626 ± 0.030** |
| Decision Tree | 0.732 | 0.571 | 0.444 | 0.500 | 0.746 | 0.624 ± 0.051 |
| Random Forest | 0.772 | 0.634 | 0.578 | 0.605 | 0.826 | 0.619 ± 0.030 |

Confusion matrices on the test split (TP / FP / TN / FN): Logistic Regression 25 / 13 / 91 / 20, Decision Tree 20 / 15 / 89 / 25, Random Forest 26 / 15 / 89 / 19.

**Task 9. Identify the best-performing model.**

**Logistic Regression**, chosen on cross-validated F1 for the diabetic class. F1 balances precision against recall, and in screening a missed diabetic costs more than a false alarm, so accuracy alone would mislead on data that is 65% negative.

The margin is small: all three cross-validated F1 scores sit within 0.007 of each other, well inside one standard deviation. On the single test split the Random Forest is marginally ahead (F1 0.605, AUC 0.826). Logistic Regression wins the tie-break on two further grounds: it is as stable as the forest across folds (± 0.030) and far easier to explain, since each coefficient states how much a feature raises the odds of diabetes. The single Decision Tree is the least stable (± 0.051) and scores worst on this test split; in an earlier run with a different split it scored best, which is exactly the variance cross-validation is there to expose.

**Task 10. Use the trained model to predict the diabetes status of new patient records.**

The chosen pipeline is saved to `models/best_model`, loaded back with `PipelineModel.load`, and applied to eight new, hypothetical patients in [data/new_patients.csv](data/new_patients.csv). The zeros in that file are unmeasured values, which the saved pipeline imputes exactly as in training.

| Patient | Glucose | BMI | Age | P(diabetes) | Prediction |
|---|---:|---:|---:|---:|---|
| P001 | 89 | 28.1 | 21 | 0.037 | Not diabetic |
| P002 | 181 | 31.2 | 45 | 0.880 | Diabetic |
| P003 | 168 | 38.4 | 48 | 0.898 | Diabetic |
| P004 | 105 | 24.1 | 24 | 0.044 | Not diabetic |
| P005 | 142 | 36.7 | 52 | 0.708 | Diabetic |
| P006 | 118 | 0 (missing) | 61 | 0.508 | Diabetic |
| P007 | 99 | 22.0 | 27 | 0.036 | Not diabetic |
| P008 | 155 | 42.8 | 39 | 0.904 | Diabetic |

## Interpretation

Glucose dominates. It carries 35% of the Random Forest's importance and the largest logistic coefficient (1.13 per standard deviation), which matches clinical practice, where blood glucose is the diagnostic test. BMI, age and the diabetes pedigree function (family history) come next in both models. Insulin and skin thickness add little, largely because half and a third of their values were imputed with a single median.

| Feature | RF importance | LR coefficient |
|---|---:|---:|
| Glucose | 0.349 | 1.129 |
| BMI | 0.165 | 0.723 |
| Age | 0.136 | 0.236 |
| DiabetesPedigreeFunction | 0.103 | 0.372 |
| Insulin | 0.079 | −0.004 |
| Pregnancies | 0.067 | 0.296 |
| SkinThickness | 0.052 | 0.036 |
| BloodPressure | 0.048 | −0.146 |

An accuracy near 78% is typical for this dataset. The weaker number is recall: at the default 0.5 threshold the chosen model finds 25 of the 45 diabetic patients in the test split. Its ROC AUC of 0.81 means it ranks patients well, so for a screening tool the threshold should be lowered (to around 0.3) to catch more cases at the price of more follow-up tests.

The predictions behave sensibly. Young patients with normal glucose and BMI score under 5%; the three patients with glucose above 150 score above 88%. Patient P006 sits on the boundary at 0.508, and four of that patient's five key measurements were missing and filled with medians. That prediction rests on imputed values, so the right action is to measure the patient, not to trust the label.

## How Spark MLlib supports distributed machine learning

MLlib's DataFrame-based API works on the same partitioned data as the rest of Spark, so every step of the pipeline runs as tasks on executors and the same code scales from this laptop to a cluster.

*Transformers* such as `SQLTransformer`, `VectorAssembler` and a fitted `StandardScaler` work row by row, so each executor transforms its own partitions with no data movement.

*Estimators* learn from all the data with distributed aggregations. `StandardScaler` computes per-partition sums and sums of squares and merges them with `treeAggregate`. `Imputer` finds medians with `approxQuantile`, a distributed quantile sketch, instead of sorting everything.

*Logistic Regression* is fitted with L-BFGS. In each iteration the driver broadcasts the current coefficients, every executor computes the loss and gradient over its partitions, and `treeAggregate` sums them back. Only a vector of nine numbers crosses the network per partition, never the rows.

*Decision Trees and Random Forests* first bin every feature into a small number of candidate split points. Each executor then computes label statistics for every (node, feature, bin) on its partitions, a `reduceByKey` merges them, and the driver picks the best split for each node. A Random Forest grows many trees in the same passes over the data, sampling rows per tree. Screenshot [02-dag-random-forest-training.png](screenshots/02-dag-random-forest-training.png) shows one such step: four tasks compute split statistics on the four partitions and shuffle 1.8 MB to the `reduceByKey` stage.

*Pipelines, cross-validation and persistence.* `Pipeline` chains the stages into one estimator, `CrossValidator` fits the folds (in parallel when its `parallelism` is raised), and `save` writes the fitted model as Parquet and JSON so any Spark cluster can load it and score new data at scale.

## References

[1] J. W. Smith, J. E. Everhart, W. C. Dickson, W. C. Knowler and R. S. Johannes, "Using the ADAP learning algorithm to forecast the onset of diabetes mellitus," *Proc. Annu. Symp. Comput. Appl. Med. Care*, pp. 261–265, 1988. https://pmc.ncbi.nlm.nih.gov/articles/PMC2245318/
