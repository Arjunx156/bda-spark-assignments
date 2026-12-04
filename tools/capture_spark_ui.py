"""Saves Spark UI screenshots for each assignment from the history server.

Start the history server first (docker compose up -d history), then run:
    uv run --with playwright python tools/capture_spark_ui.py
It drives the installed Microsoft Edge, so Playwright downloads no browser.
"""

import json
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import Page, sync_playwright

UI = "http://localhost:18080"
ROOT = Path(__file__).resolve().parent.parent


def api(path: str):
    with urlopen(f"{UI}/api/v1/{path}") as response:
        return json.load(response)


def app_id(name: str) -> str:
    return next(a["id"] for a in api("applications") if a["name"].startswith(name))


def job(app: str, description: str) -> dict:
    """Latest job whose description starts with the given text."""
    jobs = api(f"applications/{app}/jobs")
    return max((j for j in jobs if j.get("description", "").startswith(description)), key=lambda j: j["jobId"])


def sql_id(app: str, description: str) -> int:
    runs = api(f"applications/{app}/sql?details=false&length=1000")
    return max(r["id"] for r in runs if r["description"].startswith(description))


def expand(page: Page, label: str, rendered: str) -> None:
    page.get_by_text(label, exact=True).first.click()
    page.mouse.move(0, 0)  # otherwise the link's tooltip sits over the page header
    page.wait_for_selector(rendered, state="attached", timeout=15_000)
    page.wait_for_timeout(800)


def jobs_list(page: Page, app: str, _: str) -> None:
    page.goto(f"{UI}/history/{app}/jobs/")


def job_dag(page: Page, app: str, description: str) -> None:
    page.goto(f"{UI}/history/{app}/jobs/job/?id={job(app, description)['jobId']}")
    expand(page, "DAG Visualization", "#dag-viz-graph svg g")


def stage_tasks(page: Page, app: str, description: str) -> None:
    stage = max(job(app, description)["stageIds"])
    page.goto(f"{UI}/history/{app}/stages/stage/?id={stage}&attempt=0")
    expand(page, "DAG Visualization", "#dag-viz-graph svg g")
    expand(page, "Event Timeline", "#task-assignment-timeline .vis-timeline")


def sql_list(page: Page, app: str, _: str) -> None:
    page.goto(f"{UI}/history/{app}/SQL/")


def sql_plan(page: Page, app: str, description: str) -> None:
    page.goto(f"{UI}/history/{app}/SQL/execution/?id={sql_id(app, description)}")
    page.wait_for_selector("#plan-viz-graph svg g", state="attached", timeout=15_000)


def sql_plan_details(page: Page, app: str, description: str) -> None:
    """Plan graph plus the text plan, which shows PushedFilters and ReadSchema. Only for short plans."""
    sql_plan(page, app, description)
    page.get_by_text("Details", exact=True).first.click()
    page.mouse.move(0, 0)
    page.wait_for_timeout(800)


def history_home(page: Page, _: str, __: str) -> None:
    page.goto(f"{UI}/")
    page.wait_for_selector("#history-summary-table tbody tr", timeout=15_000)


SHOTS = {
    ("assignment-1-rdd", "A1 Student"): [
        ("01-jobs.png", jobs_list, ""),
        ("02-dag-reduceByKey-two-stages.png", job_dag, "3c:"),
        ("03-dag-skipped-stage-shuffle-reuse.png", job_dag, "5: same result again"),
        ("04-dag-join-copartitioned.png", job_dag, "6:"),
        ("05-stage-tasks-on-four-cores.png", stage_tasks, "7: where each partition ran"),
    ],
    ("assignment-2-dataframes", "A2 Sales"): [
        ("00-history-server.png", history_home, ""),
        ("01-jobs.png", jobs_list, ""),
        ("02-sql-queries.png", sql_list, ""),
        ("03-plan-revenue-by-category.png", sql_plan, "3d:"),
        ("04-dag-revenue-by-category.png", job_dag, "3d:"),
        ("05-plan-pushdown-lazy-demo.png", sql_plan_details, "7:"),
        ("06-plan-window-rank.png", sql_plan, "4d:"),
    ],
    ("assignment-3-mllib", "A3 Diabetes"): [
        ("01-jobs.png", jobs_list, ""),
        ("02-dag-random-forest-training.png", job_dag, "7: train Random Forest"),
    ],
}


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        for (folder, app_name), shots in SHOTS.items():
            app = app_id(app_name)
            out = ROOT / folder / "screenshots"
            out.mkdir(exist_ok=True)
            for filename, open_view, description in shots:
                open_view(page, app, description)
                page.wait_for_load_state("networkidle")
                page.screenshot(path=out / filename, full_page=True)
                print(f"{folder}/screenshots/{filename}")
        browser.close()


if __name__ == "__main__":
    main()
