# Assignment 1: Student Academic Performance Analysis Using Apache Spark RDDs

A Scala application that loads a university's student records into a Spark RDD and analyses them with transformations and actions. The code is [StudentAnalysis.scala](src/main/scala/edu/amrita/bda/StudentAnalysis.scala), the full console output is [output/run_output.txt](output/run_output.txt), and the Spark UI screenshots are in [screenshots/](screenshots/).

Run from the repository root:

```
docker compose run --rm build-a1    # sbt package -> target/scala-2.12/student-performance-rdd_2.12-1.0.jar
docker compose run --rm a1          # spark-submit --class edu.amrita.bda.StudentAnalysis <jar>
```

---

**Task 1. Create a Scala application and define an entity class named Student with attributes such as Student ID, Name, Department, Semester, and Marks.**

`Student` is a Scala case class. Case classes are immutable, compare by value and are serializable, which Spark needs to ship records from the driver to the executors.

```scala
case class Student(id: Int, name: String, department: String, semester: Int, marks: Double)
```

The application is the `StudentAnalysis` object. Its `main` method creates the `SparkContext`, runs every task and stops the context. sbt builds it into a jar ([build.sbt](build.sbt)), with Spark marked `Provided` because `spark-submit` supplies it at runtime.

**Task 2. Create multiple Student objects and convert the collection into an RDD.**

The application defines 24 `Student` objects across five departments (CSE, AIE, ECE, EEE, MECH) and semesters 1 to 7, then distributes them over four partitions:

```scala
val students: RDD[Student] = sc.parallelize(records, numSlices = 4)
```

```
24 Student objects parallelized into RDD #0 with 4 partitions
master = local[4], default parallelism = 4
```

The same records are exported as [data/students.csv](data/students.csv) for reference.

**Task 3. Perform the RDD operations.**

| Operation | RDD code | Result |
|---|---|---|
| Display all records | `students.sortBy(_.id).collect()` | All 24 records, printed as a table |
| Marks above 75 | `students.filter(_.marks > 75)` | 14 students, led by Priya Suresh (96.5) and Sneha Varma (94.0) |
| Students per department | `students.map(s => (s.department, 1)).reduceByKey(_ + _)` | CSE 6, AIE 5, ECE 5, EEE 4, MECH 4 |
| Average marks | `students.map(s => (s.marks, 1)).reduce { case ((m1, c1), (m2, c2)) => (m1 + m2, c1 + c2) }` | 77.44 across all 24 students |
| Average per department | `aggregateByKey((0.0, 0))(...)` then `mapValues(sum / n)` | AIE 82.10, CSE 82.00, EEE 77.25, ECE 72.40, MECH 71.25 |
| Highest marks | `students.reduce((a, b) => if (a.marks >= b.marks) a else b)` | Priya Suresh, ID 112, AIE, semester 7, 96.5 |

The average is computed as a (sum, count) pair in a single `reduce`, so Spark makes one pass over the data instead of two. From the run:

```
== Task 3b. Students who scored more than 75 marks =======================
  ID   Name                   Dept  Sem  Marks
  112  Priya Suresh           AIE     7   96.5
  108  Sneha Varma            CSE     3   94.0
  123  Gokul Prakash          CSE     7   92.0
  ...
14 of 24 students scored more than 75
```

**Task 4. Demonstrate the difference between RDD transformations and actions.**

A transformation describes a new RDD and returns at once without touching data. An action runs a job on the cluster and returns a value to the driver. To prove it, the RDD is wrapped in a `map` that increments an accumulator for every record it reads:

```
  operation                      kind           records   time ms  returns
  filter(department == CSE)      transformation       0     13.58  RDD #19 (MapPartitionsRDD)
  map(name.toUpperCase)          transformation       0     13.21  RDD #20 (MapPartitionsRDD)
  count()                        action              24    112.55  Long 6
  first()                        action               1    108.16  String AARAV MENON
  collect()                      action              24     91.22  Array(AARAV MENON, ANANYA KRISHNAN, ...)
```

The two transformations read no records and return new RDD objects. Their few milliseconds are the driver checking that each closure can be serialized. `count()` and `collect()` each launch a job that reads all 24 records from the source again. `first()` stops after one record because the very first student is in CSE.

| Transformations used | Actions used |
|---|---|
| `map`, `filter`, `reduceByKey`, `aggregateByKey`, `mapValues`, `join`, `sortBy`, `mapPartitionsWithIndex` | `collect`, `count`, `first`, `reduce` |
| Return an RDD; lazy; narrow (`map`, `filter`) or wide (`reduceByKey`, `join`) | Return a value to the driver; trigger a job |

One exception is worth knowing. `sortBy` is a transformation, yet it launches a small job straight away to sample the keys and pick range boundaries for its partitioner. The Spark UI shows it as a separate `sortBy` job before each `collect` in tasks 3a and 3b ([01-jobs.png](screenshots/01-jobs.png)).

**Task 5. Execute multiple transformations and observe Spark's lazy evaluation behaviour.**

A chain of `map → filter → map` keeps only senior students (semester 5 and above). The accumulator counts how many source records were evaluated after each step:

```
Defined map -> filter -> map in 27.2 ms. Records evaluated: 0 (nothing has run yet)
count() #1 found 13 senior students. Records evaluated: 24 (the chain ran once, as one stage)
count() #2 -> records evaluated: 48 (no cache, so Spark replayed the lineage from the source)
cache() then count() #3 -> records evaluated: 72 (computed once more and kept in memory)
count() #4 -> records evaluated: 72 (read from cached partitions; the first map() never ran)
```

Three things follow. Nothing runs until an action. An uncached RDD is recomputed from its lineage for every action, so the second count costs as much as the first. After `cache()`, the next action stores the partitions in memory and later actions read them without re-running the chain. Because all three steps are narrow, Spark pipelines them into a single stage: each record flows through `map`, `filter` and `map` in one pass, with no intermediate collection.

The same holds for shuffles. Collecting a `reduceByKey` result twice runs two jobs, but the second skips its map stage because the shuffle files already exist ([03-dag-skipped-stage-shuffle-reuse.png](screenshots/03-dag-skipped-stage-shuffle-reuse.png)).

**Task 6. Examine the DAG generated by Spark for the implemented operations.**

The department report joins the per-department counts with the per-department averages. `toDebugString` prints its lineage, where every `+-` indent marks a shuffle boundary and therefore a new stage:

```
(4) MapPartitionsRDD[29] at mapValues at StudentAnalysis.scala:160 []
 |  MapPartitionsRDD[28] at join at StudentAnalysis.scala:160 []
 |  MapPartitionsRDD[27] at join at StudentAnalysis.scala:160 []
 |  CoGroupedRDD[26] at join at StudentAnalysis.scala:160 []
 |  ShuffledRDD[13] at reduceByKey at StudentAnalysis.scala:64 []
 +-(4) MapPartitionsRDD[12] at map at StudentAnalysis.scala:64 []
    |  students ParallelCollectionRDD[0] at parallelize at StudentAnalysis.scala:47 []
 |  MapPartitionsRDD[17] at mapValues at StudentAnalysis.scala:77 []
 |  ShuffledRDD[16] at aggregateByKey at StudentAnalysis.scala:76 []
 +-(4) MapPartitionsRDD[15] at map at StudentAnalysis.scala:75 []
    |  students ParallelCollectionRDD[0] at parallelize at StudentAnalysis.scala:47 []
```

The DAG scheduler cuts the graph at each shuffle dependency. Narrow operations on either side of a cut are pipelined into one stage, and a stage cannot start until the stages it depends on have written their shuffle output.

![Join DAG with two skipped stages](screenshots/04-dag-join-copartitioned.png)

*Figure 1: the join job. Stages 23 and 24 (grey, skipped) are the map sides of `reduceByKey` and `aggregateByKey`, already computed in tasks 3c and 3d, so Spark reuses their shuffle files. The join itself sits inside stage 25 with no new shuffle, because both inputs are already hash-partitioned the same way into four partitions.*

![reduceByKey DAG](screenshots/02-dag-reduceByKey-two-stages.png)

*Figure 2: task 3c. `parallelize → map` forms the map stage; `reduceByKey` starts a new stage after the shuffle.*

**Task 7. Explain how Spark distributes the processing tasks across the cluster.**

A Spark application has one **driver** and many **executors**. The driver runs `main`, builds the RDD lineage and, when an action is called, hands it to the **DAG scheduler**, which splits the job into stages at every shuffle. The **task scheduler** then turns each stage into one **task per partition** and sends the tasks to executors through the cluster manager (standalone, YARN or Kubernetes). Each executor runs its tasks in parallel, one per core, keeps cached partitions in its memory and writes shuffle files for the next stage. If a task fails, the scheduler reruns it elsewhere and rebuilds any lost partition from its lineage. This is why RDDs are called resilient.

This run used `local[4]`: the driver and a single executor share one JVM with four task slots. The application prints where each partition ran:

```
4 partitions -> 4 tasks per stage, run on 4 cores
  partition 0 -> stage 26, task  89, executor driver, thread 'Executor task launch worker for task 0.0 in stage 26.0 (TID 89)'
      students 101, 102, 103, 104, 105, 106
  partition 1 -> stage 26, task  90, executor driver, thread '... task 1.0 in stage 26.0 (TID 90)'
      students 107, 108, 109, 110, 111, 112
  ...
reduceByKey sends each department to one of 4 reduce tasks (HashPartitioner):
  reduce partition 0 <- (empty)
  reduce partition 1 <- AIE, CSE, EEE, MECH
  reduce partition 2 <- (empty)
  reduce partition 3 <- ECE
```

`parallelize` split the 24 students into four contiguous slices of six, and each slice became one task on its own thread. After the shuffle, `HashPartitioner` places each department in reduce partition `hash(key) mod 4`. With only five keys, four landed in the same partition and two tasks had nothing to do. On a real cluster that imbalance is the **data skew** problem, usually fixed by choosing more partitions or salting the keys.

![Stage with four parallel tasks](screenshots/05-stage-tasks-on-four-cores.png)

*Figure 3: stage 26. The event timeline shows the four tasks overlapping in time on the four cores, all PROCESS_LOCAL because the data was already in the executor's memory.*

## Screenshots

| File | Shows |
|---|---|
| [01-jobs.png](screenshots/01-jobs.png) | Every job, named after its task through `setJobDescription` |
| [02-dag-reduceByKey-two-stages.png](screenshots/02-dag-reduceByKey-two-stages.png) | Two stages split by the `reduceByKey` shuffle |
| [03-dag-skipped-stage-shuffle-reuse.png](screenshots/03-dag-skipped-stage-shuffle-reuse.png) | A repeated action skipping its map stage |
| [04-dag-join-copartitioned.png](screenshots/04-dag-join-copartitioned.png) | Join of two co-partitioned RDDs, both map stages skipped |
| [05-stage-tasks-on-four-cores.png](screenshots/05-stage-tasks-on-four-cores.png) | Task timeline for one stage across four cores |
