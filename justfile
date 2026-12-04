set windows-shell := ["pwsh", "-NoLogo", "-NoProfile", "-Command"]

# lint the Python and validate the compose file
check:
    ruff check .
    ruff format --check .
    docker compose config --quiet

# build the Spark image and compile the Scala application
build:
    docker compose build
    docker compose run --rm build-a1

# Assignment 1: Scala RDD analysis
a1:
    docker compose run --rm a1

# Assignment 2: DataFrame sales analysis
a2:
    docker compose run --rm a2

# Assignment 3: MLlib diabetes pipeline
a3:
    docker compose run --rm a3

# Spark UI for finished runs at http://localhost:18080
history:
    docker compose up -d history

# save Spark UI screenshots into each assignment (needs `just history`)
screenshots:
    uv run --with playwright python tools/capture_spark_ui.py

# rebuild the synthetic sales dataset
sales-data:
    python assignment-2-dataframes/tools/generate_sales.py
