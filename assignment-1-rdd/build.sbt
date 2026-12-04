ThisBuild / scalaVersion := "2.12.18"
ThisBuild / organization := "edu.amrita.bda"
ThisBuild / developers := List(
  Developer("Arjunx156", "Arjun Krishnan", "", url("https://github.com/Arjunx156"))
)

lazy val root = (project in file("."))
  .settings(
    name := "student-performance-rdd",
    version := "1.0",
    // Provided: spark-submit supplies Spark at runtime, so the jar stays tiny.
    libraryDependencies += "org.apache.spark" %% "spark-core" % "3.5.10" % Provided
  )
