package edu.amrita.bda

import org.apache.spark.rdd.RDD
import org.apache.spark.{SparkConf, SparkContext, SparkEnv, TaskContext}

/** One student's entry in the university's academic register. */
case class Student(id: Int, name: String, department: String, semester: Int, marks: Double)

object StudentAnalysis {

  val records: Seq[Student] = Seq(
    Student(101, "Aarav Menon", "CSE", 5, 88.5),
    Student(102, "Diya Nair", "AIE", 3, 91.0),
    Student(103, "Rohan Iyer", "ECE", 5, 67.5),
    Student(104, "Ananya Krishnan", "CSE", 7, 79.0),
    Student(105, "Vikram Pillai", "MECH", 3, 58.0),
    Student(106, "Meera Raghavan", "EEE", 5, 82.5),
    Student(107, "Karthik Subramanian", "AIE", 5, 73.0),
    Student(108, "Sneha Varma", "CSE", 3, 94.0),
    Student(109, "Adithya Das", "ECE", 7, 76.5),
    Student(110, "Lakshmi Prasad", "MECH", 5, 69.0),
    Student(111, "Nikhil Rao", "EEE", 3, 71.5),
    Student(112, "Priya Suresh", "AIE", 7, 96.5),
    Student(113, "Harish Kumar", "CSE", 1, 64.0),
    Student(114, "Kavya Mohan", "ECE", 3, 85.0),
    Student(115, "Siddharth Menon", "MECH", 7, 77.0),
    Student(116, "Gayathri Nambiar", "EEE", 7, 89.0),
    Student(117, "Rahul Chandran", "AIE", 1, 62.5),
    Student(118, "Nandana Ajith", "CSE", 5, 74.5),
    Student(119, "Varun Shankar", "ECE", 1, 55.0),
    Student(120, "Aishwarya Ramesh", "MECH", 1, 81.0),
    Student(121, "Abhinav Joseph", "EEE", 1, 66.0),
    Student(122, "Devika Unnikrishnan", "AIE", 3, 87.5),
    Student(123, "Gokul Prakash", "CSE", 7, 92.0),
    Student(124, "Riya Thomas", "ECE", 5, 78.0)
  )

  def main(args: Array[String]): Unit = {
    val sc = new SparkContext(new SparkConf().setAppName("A1 Student Performance (RDD)"))
    sc.setLogLevel("WARN")
    try run(sc)
    finally sc.stop()
  }

  def run(sc: SparkContext): Unit = {
    heading("Tasks 1-2. Student objects into an RDD")
    val students: RDD[Student] = sc.parallelize(records, numSlices = 4).setName("students")
    println(s"${records.size} Student objects parallelized into RDD #${students.id} with ${students.getNumPartitions} partitions")
    println(s"master = ${sc.master}, default parallelism = ${sc.defaultParallelism}")

    heading("Task 3a. All student records")
    printTable(describe(sc, "3a: display all records") {
      students.sortBy(_.id).collect()
    })

    heading("Task 3b. Students who scored more than 75 marks")
    val above75 = describe(sc, "3b: filter marks > 75") {
      students.filter(_.marks > 75).sortBy(-_.marks).collect()
    }
    printTable(above75)
    println(s"${above75.length} of ${records.size} students scored more than 75")

    heading("Task 3c. Number of students in each department")
    val perDept = students.map(s => (s.department, 1)).reduceByKey(_ + _)
    describe(sc, "3c: students per department (reduceByKey)") {
      perDept.collect().sortBy(_._1)
    }.foreach { case (dept, n) => println(f"  $dept%-5s $n%2d students") }

    heading("Task 3d. Average marks")
    val (total, count) = describe(sc, "3d: overall average (reduce)") {
      students.map(s => (s.marks, 1)).reduce { case ((m1, c1), (m2, c2)) => (m1 + m2, c1 + c2) }
    }
    println(f"Average marks of all $count students: ${total / count}%.2f")
    val deptAvg = students
      .map(s => (s.department, s.marks))
      .aggregateByKey((0.0, 0))((acc, m) => (acc._1 + m, acc._2 + 1), (a, b) => (a._1 + b._1, a._2 + b._2))
      .mapValues { case (sum, n) => sum / n }
    println("Average marks per department:")
    describe(sc, "3d: average per department (aggregateByKey)") {
      deptAvg.collect().sortBy(-_._2)
    }.foreach { case (dept, avg) => println(f"  $dept%-5s $avg%6.2f") }

    heading("Task 3e. Student with the highest marks")
    val top = describe(sc, "3e: highest marks (reduce)") {
      students.reduce((a, b) => if (a.marks >= b.marks) a else b)
    }
    println(s"${top.name} (ID ${top.id}, ${top.department}, semester ${top.semester}) with ${top.marks} marks")

    transformationsVsActions(sc, students)
    lazyEvaluation(sc, students)
    dagAndLineage(sc, perDept, deptAvg)
    distribution(sc, students, perDept)
  }

  /** Task 4: transformations return a new RDD at once; actions run a job and return a value. */
  def transformationsVsActions(sc: SparkContext, students: RDD[Student]): Unit = {
    heading("Task 4. Transformations vs actions")
    val touched = sc.longAccumulator("records touched (task 4)")
    val tracked = students.map { s => touched.add(1); s }

    def step[T](op: String, kind: String)(body: => T): T = {
      val before = touched.sum
      val t0 = System.nanoTime()
      val result = describe(sc, s"4: $op")(body)
      val ms = (System.nanoTime() - t0) / 1e6
      val returned = result match {
        case r: RDD[_]   => s"RDD #${r.id} (${r.getClass.getSimpleName})"
        case a: Array[_] => s"Array(${a.mkString(", ")})"
        case other       => s"${other.getClass.getSimpleName} $other"
      }
      println(f"  $op%-30s $kind%-14s ${touched.sum - before}%7d $ms%9.2f  $returned")
      result
    }

    println(f"  ${"operation"}%-30s ${"kind"}%-14s ${"records"}%7s ${"time ms"}%9s  returns")
    val cse = step("filter(department == CSE)", "transformation")(tracked.filter(_.department == "CSE"))
    val names = step("map(name.toUpperCase)", "transformation")(cse.map(_.name.toUpperCase))
    step("count()", "action")(names.count())
    step("first()", "action")(names.first())
    step("collect()", "action")(names.collect())
    println("Transformations touch no records and launch no job: they only add a step to the lineage.")
    println("Their few milliseconds are the driver checking that each closure can be serialized.")
    println("count() and collect() each launch a job that re-reads all 24 source records.")
    println("first() stops as soon as it finds one CSE student, so it touched a single record.")
  }

  /** Task 5: nothing runs until an action, and an uncached RDD is recomputed for every action. */
  def lazyEvaluation(sc: SparkContext, students: RDD[Student]): Unit = {
    heading("Task 5. Lazy evaluation")
    val evaluated = sc.longAccumulator("records evaluated (task 5)")
    val t0 = System.nanoTime()
    val seniors = students
      .map { s => evaluated.add(1); s }
      .filter(_.semester >= 5)
      .map(s => s.copy(name = s.name.toUpperCase))
    val defineMs = (System.nanoTime() - t0) / 1e6
    println(f"Defined map -> filter -> map in $defineMs%.1f ms. Records evaluated: ${evaluated.sum} (nothing has run yet)")

    val n = describe(sc, "5: count #1 (runs the lineage)")(seniors.count())
    println(s"count() #1 found $n senior students. Records evaluated: ${evaluated.sum} (the chain ran once, as one stage)")
    describe(sc, "5: count #2 (no cache, recomputes)")(seniors.count())
    println(s"count() #2 -> records evaluated: ${evaluated.sum} (no cache, so Spark replayed the lineage from the source)")
    seniors.cache()
    describe(sc, "5: count #3 (computes and caches)")(seniors.count())
    println(s"cache() then count() #3 -> records evaluated: ${evaluated.sum} (computed once more and kept in memory)")
    describe(sc, "5: count #4 (served from cache)")(seniors.count())
    println(s"count() #4 -> records evaluated: ${evaluated.sum} (read from cached partitions; the first map() never ran)")

    val bestPerDept = seniors.map(s => (s.department, s.marks)).reduceByKey(_ max _)
    val best = describe(sc, "5: best senior per department (shuffle)")(bestPerDept.collect())
    describe(sc, "5: same result again (shuffle reused)")(bestPerDept.collect())
    println(s"Best senior marks per department: ${best.sortBy(_._1).map { case (d, m) => s"$d $m" }.mkString(", ")}")
    println("Collecting the reduceByKey result twice runs two jobs, but the second skips its map stage")
    println("because the shuffle files already exist. The Spark UI lists it as a skipped stage.")
    seniors.unpersist()
  }

  /** Task 6: the lineage Spark turns into a DAG of stages, split at every shuffle. */
  def dagAndLineage(sc: SparkContext, perDept: RDD[(String, Int)], deptAvg: RDD[(String, Double)]): Unit = {
    heading("Task 6. Lineage and DAG")
    val report = perDept.join(deptAvg).mapValues { case (n, avg) => f"$n students, average $avg%.2f" }
    println("report.toDebugString (each indent step is a shuffle boundary, i.e. a new stage):")
    println(report.toDebugString)
    describe(sc, "6: department report (join)") {
      report.collect().sortBy(_._1)
    }.foreach { case (dept, line) => println(f"  $dept%-5s $line") }
    println("perDept and deptAvg share HashPartitioner(4), so the join needs no new shuffle,")
    println("and their map stages were already run in tasks 3c and 3d, so the UI shows them as skipped.")
  }

  /** Task 7: one task per partition, scheduled onto executor cores. */
  def distribution(sc: SparkContext, students: RDD[Student], perDept: RDD[(String, Int)]): Unit = {
    heading("Task 7. How the work is split across the cluster")
    println(s"${students.getNumPartitions} partitions -> ${students.getNumPartitions} tasks per stage, run on ${sc.defaultParallelism} cores")
    describe(sc, "7: where each partition ran") {
      students.mapPartitionsWithIndex { (index, rows) =>
        val ctx = TaskContext.get()
        val ids = rows.map(_.id).mkString(", ")
        Iterator(
          f"  partition $index -> stage ${ctx.stageId()}, task ${ctx.taskAttemptId()}%3d, " +
            s"executor ${SparkEnv.get.executorId}, thread '${Thread.currentThread().getName}'\n      students $ids"
        )
      }.collect()
    }.foreach(println)

    val partitioner = perDept.partitioner.map(_.getClass.getSimpleName).getOrElse("none")
    println(s"\nreduceByKey sends each department to one of ${perDept.getNumPartitions} reduce tasks ($partitioner):")
    val placed = describe(sc, "7: department to reduce partition") {
      perDept.mapPartitionsWithIndex((i, it) => Iterator((i, it.map(_._1).toList.sorted))).collect()
    }
    placed.foreach { case (i, depts) =>
      println(s"  reduce partition $i <- ${if (depts.isEmpty) "(empty)" else depts.mkString(", ")}")
    }
    println("Hashing five keys into four buckets is not guaranteed to balance: here one reduce task")
    println("does most of the work while others sit idle. On large data this is the data-skew problem.")
  }

  /** Runs an action under a job description so the Spark UI names the job. */
  def describe[T](sc: SparkContext, text: String)(action: => T): T = {
    sc.setJobDescription(text)
    try action
    finally sc.setJobDescription(null)
  }

  def heading(title: String): Unit = println(s"\n== $title ${"=" * ((70 - title.length) max 3)}")

  def printTable(rows: Seq[Student]): Unit = {
    println(f"  ${"ID"}%-4s ${"Name"}%-22s ${"Dept"}%-5s ${"Sem"}%3s ${"Marks"}%6s")
    rows.foreach(s => println(f"  ${s.id}%-4d ${s.name}%-22s ${s.department}%-5s ${s.semester}%3d ${s.marks}%6.1f"))
  }
}
