"""Data profile and gap report, computed in PySpark.

The report answers: what did the raw files contain, what was kept, and what is
missing or suspicious in what was kept (key duplicates, calendar holes, sale
days without a price, long zero runs that look like stock-outs or delistings).
"""

from __future__ import annotations

import json

from pyspark.sql import Window, functions as F

from .config import Config


def _one(df, *exprs) -> dict:
    row = df.agg(*exprs).collect()[0]
    return {k: (float(v) if isinstance(v, float) else v) for k, v in row.asDict().items()}


def zero_runs(sales):
    """Longest run of consecutive zero-sale days per series (after launch)."""
    w = Window.partitionBy("series_id").orderBy("day")
    flagged = sales.withColumn("is_sale", (F.col("units") > 0).cast("int")).withColumn(
        "grp", F.sum("is_sale").over(w)
    )
    runs = (
        flagged.where(F.col("units") == 0)
        .groupBy("series_id", "grp")
        .agg(F.count("*").alias("run_len"))
    )
    return runs.groupBy("series_id").agg(F.max("run_len").alias("longest_zero_run"))


def build_gap_report(tables: dict, cfg: Config) -> dict:
    raw = tables["_raw"]
    sales, calendar, price = tables["sales"], tables["calendar"], tables["price"]
    all_days = tables["_sales_all_days"]

    report: dict = {"state_id": cfg.state_id, "n_items_requested": cfg.n_items}
    report["raw"] = {
        "series_in_file": raw.n_raw_series,
        "day_columns": len(raw.day_columns),
        "calendar_rows": raw.calendar.count(),
        "price_rows_in_file": raw.prices.count(),
    }

    # --- calendar -----------------------------------------------------------
    cal = _one(
        calendar,
        F.count("*").alias("rows"),
        F.countDistinct("date").alias("distinct_dates"),
        F.min("date").alias("first_date"),
        F.max("date").alias("last_date"),
        F.sum(F.col("event_name").isNotNull().cast("int")).alias("event_days"),
        F.sum("snap").alias("snap_days"),
    )
    span = calendar.agg(F.datediff(F.max("date"), F.min("date")).alias("s")).collect()[0]["s"] + 1
    cal["missing_dates"] = span - cal["distinct_dates"]
    cal["first_date"], cal["last_date"] = str(cal["first_date"]), str(cal["last_date"])
    report["calendar"] = cal

    # --- what was kept ------------------------------------------------------
    kept = _one(
        sales,
        F.countDistinct("series_id").alias("series"),
        F.countDistinct("item_id").alias("items"),
        F.countDistinct("store_id").alias("stores"),
        F.count("*").alias("rows"),
        F.min("date").alias("first_date"),
        F.max("date").alias("last_date"),
        F.sum("units").alias("total_units"),
        F.avg((F.col("units") == 0).cast("double")).alias("zero_share"),
        F.sum(F.col("units").isNull().cast("int")).alias("null_units"),
        F.sum((F.col("units") < 0).cast("int")).alias("negative_units"),
    )
    kept["first_date"], kept["last_date"] = str(kept["first_date"]), str(kept["last_date"])
    kept["duplicate_keys"] = kept["rows"] - sales.select("series_id", "day").distinct().count()
    report["sales_kept"] = kept

    all_rows = all_days.count()
    report["pre_launch"] = {
        "rows_dropped": all_rows - kept["rows"],
        "share_of_rows": (all_rows - kept["rows"]) / all_rows if all_rows else 0.0,
        "series_launched_after_day_1": sales.groupBy("series_id")
        .agg(F.min("day").alias("d0"))
        .where(F.col("d0") > 1)
        .count(),
        "series_never_priced": all_days.select("series_id").distinct().count() - kept["series"],
    }

    # --- price coverage -----------------------------------------------------
    with_week = sales.join(calendar.select("day", "week_id"), "day")
    no_price = with_week.join(price, ["item_id", "store_id", "week_id"], "left_anti").count()
    p = _one(
        price,
        F.count("*").alias("rows"),
        F.min("price").alias("min_price"),
        F.max("price").alias("max_price"),
    )
    changes = (
        price.withColumn(
            "prev", F.lag("price").over(Window.partitionBy("item_id", "store_id").orderBy("week_id"))
        )
        .where(F.col("prev").isNotNull() & (F.col("prev") != F.col("price")))
        .count()
    )
    p["sale_days_without_price"] = no_price
    p["price_changes"] = changes
    report["price"] = p

    # --- demand shape -------------------------------------------------------
    per_series = sales.groupBy("series_id").agg(
        F.avg((F.col("units") == 0).cast("double")).alias("zero_share"),
        F.avg("units").alias("mean_units"),
    )
    last_window = sales.where(
        F.col("day") > sales.agg(F.max("day")).collect()[0][0] - cfg.holdout_days
    ).groupBy("series_id").agg(F.sum("units").alias("u"))
    runs = zero_runs(sales)
    shape = _one(
        per_series,
        F.sum((F.col("zero_share") > 0.5).cast("int")).alias("series_over_half_zero_days"),
        F.expr("percentile_approx(mean_units, 0.5)").alias("median_daily_units"),
        F.expr("percentile_approx(zero_share, 0.5)").alias("median_zero_share"),
    )
    shape["series_with_zero_sales_in_last_window"] = last_window.where(F.col("u") == 0).count()
    shape["series_with_zero_run_over_56_days"] = runs.where(F.col("longest_zero_run") > 56).count()
    report["demand"] = shape

    report["checks"] = {
        "no_duplicate_keys": kept["duplicate_keys"] == 0,
        "no_calendar_holes": cal["missing_dates"] == 0,
        "no_null_or_negative_units": kept["null_units"] == 0 and kept["negative_units"] == 0,
        "every_sale_day_has_price": no_price == 0,
    }
    return report


def report_markdown(report: dict) -> str:
    lines = ["# Data profile and gap report", ""]
    for section, values in report.items():
        if not isinstance(values, dict):
            lines.append(f"- **{section}**: {values}")
            continue
        lines += ["", f"## {section}", "", "| field | value |", "|---|---|"]
        for k, v in values.items():
            if isinstance(v, float):
                v = f"{v:.4f}"
            lines.append(f"| {k} | {v} |")
    return "\n".join(lines) + "\n"


def write_gap_report(report: dict, cfg: Config) -> None:
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    (cfg.results_dir / "gap_report.json").write_text(json.dumps(report, indent=2, default=str))
    (cfg.results_dir / "gap_report.md").write_text(report_markdown(report))
