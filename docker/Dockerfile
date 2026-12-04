# Spark 3.5.10 (Scala 2.12, Java 17, Python 3) plus numpy, which pyspark.ml needs.
FROM apache/spark:3.5.10-java17-python3

# Root keeps writes to the bind-mounted project folder simple on Windows and macOS hosts.
USER root
RUN pip3 install --no-cache-dir numpy==1.26.4

COPY spark-defaults.conf /opt/spark/conf/spark-defaults.conf
