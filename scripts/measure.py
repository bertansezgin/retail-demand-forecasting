"""Reproducible measurement: runs the pipeline (with --rerun) and writes the
numbers that appear in README.md.

    uv run python scripts/measure.py --rerun   # everything, from the raw files
    uv run python scripts/measure.py           # only re-tabulate existing artifacts

Outputs reports/results.md and reports/results.json, and replaces the block
between the RESULTS markers in README.md, so no number in the README is typed
by hand.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast.config import load_config  # noqa: E402

MODEL_NAMES = {"seasonal_naive": "Seasonal naive (last week)", "ets": "ETS (AutoETS, weekly)",
               "lightgbm_lag28": "LightGBM, one model (28-day-old features)",
               "lightgbm": "LightGBM, one model per forecast week"}


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


def money(x: float) -> str:
    return f"${x:,.0f}"


def load(cfg) -> dict:
    r = cfg.results_dir
    return {
        "gap": json.loads((r / "gap_report.json").read_text()),
        "metrics": json.loads((r / "metrics.json").read_text()),
        "repl": json.loads((r / "replenishment.json").read_text()),
        "timings": json.loads((r / "timings.json").read_text()),
    }


def tables(d: dict, cfg) -> tuple[str, dict]:
    gap, m, repl, tim = d["gap"], d["metrics"], d["repl"], d["timings"]
    kept = gap["sales_kept"]
    out = [f"Measured on {date.today().isoformat()} by `scripts/measure.py`.", ""]

    out += ["**Data**", "", "| | |", "|---|---|",
            f"| State | {gap['state_id']} |",
            f"| Series (SKU x store) | {kept['series']:,} ({kept['items']:,} items x {kept['stores']} stores) |",
            f"| Days | {kept['first_date']} to {kept['last_date']} |",
            f"| Rows after dropping pre-launch days | {kept['rows']:,} |",
            f"| Pre-launch rows dropped | {gap['pre_launch']['rows_dropped']:,} ({pct(gap['pre_launch']['share_of_rows'])}) |",
            f"| Zero-sale days | {pct(kept['zero_share'])} |",
            f"| Series with zero sales on more than half of days | {gap['demand']['series_over_half_zero_days']:,} |",
            f"| Data checks passed | {sum(gap['checks'].values())} of {len(gap['checks'])} |", ""]

    o = {(r["stage"], r["model"]): r for r in m["overall"]}
    origins = m["origins"]
    out += [f"**Forecast accuracy** (28-day horizon; backtest = 3 rolling origins, days "
            f"{origins['fold_1']}-{origins['holdout'] - 1}; hold-out = days {origins['holdout']}-"
            f"{origins['future'] - 1}, scored once at the end)", "",
            "| Model | Backtest WAPE | Backtest bias | Hold-out WAPE | Hold-out bias | Median series WAPE (hold-out) |",
            "|---|---|---|---|---|---|"]
    for k, name in MODEL_NAMES.items():
        b, h = o[("backtest", k)], o[("holdout", k)]
        out.append(f"| {name} | {pct(b['wape'])} | {b['bias']:+.1%} | {pct(h['wape'])} | {h['bias']:+.1%} | "
                   f"{pct(h['series_wape_median'])} |")
    best_base = min(o[("holdout", "seasonal_naive")]["wape"], o[("holdout", "ets")]["wape"])
    lgb_h = o[("holdout", "lightgbm")]["wape"]
    out += ["", f"LightGBM hold-out WAPE vs the better baseline: {lgb_h - best_base:+.1%} points "
                f"({(lgb_h - best_base) / best_base:+.1%} relative).", ""]

    cats = [r for r in m["by_category"] if r["stage"] == "holdout"]
    out += ["**Hold-out WAPE by category**", "", "| Category | " + " | ".join(MODEL_NAMES.values()) + " |",
            "|---|" + "---|" * len(MODEL_NAMES)]
    for cat in sorted({r["cat_id"] for r in cats}):
        vals = {r["model"]: r["wape"] for r in cats if r["cat_id"] == cat}
        out.append(f"| {cat} | " + " | ".join(pct(vals[k]) for k in MODEL_NAMES) + " |")
    out.append("")

    sc = repl["scenarios"]
    def find(lead, sl, pol):
        return next(r for r in sc if r["lead_time_days"] == lead and r["service_level_target"] == sl
                    and r["policy"] == pol)
    u, op = find(cfg.lead_time_days, cfg.service_level, "uniform"), find(cfg.lead_time_days, cfg.service_level, "optimised")
    sol = op["solver"]
    out += [f"**Replenishment** ((s, S), daily review, lost sales; lead time {cfg.lead_time_days} days; "
            f"simulated on the {u['days']} hold-out days for {u['series']:,} series)", "",
            "| Policy | Fill rate | Avg stock value | Lost units | Holding cost | Lost margin | Holding + lost margin |",
            "|---|---|---|---|---|---|---|"]
    for r, name in ((u, f"Uniform: every SKU at {cfg.service_level:.0%} cycle service"),
                    (op, "MIP: one level per segment, same stock budget")):
        out.append(f"| {name} | {pct(r['sim_fill_rate'])} | {money(r['sim_avg_stock_value'])} | "
                   f"{r['sim_lost_units']:,.0f} | {money(r['sim_holding_cost'])} | {money(r['sim_lost_margin'])} | "
                   f"{money(r['sim_total_cost'])} |")
    fold_gain = (sol["fold_cost"] - sol["fold_cost_uniform"]) / sol["fold_cost_uniform"]
    hold_gain = (op["sim_total_cost"] - u["sim_total_cost"]) / u["sim_total_cost"]
    out += ["", f"On the backtest folds the MIP plan costs {fold_gain:+.1%} against uniform; on the hold-out "
                f"{hold_gain:+.1%}. Levels chosen per segment: {', '.join(f'{v:.3g}' for v in sol['levels_by_segment'])} "
                f"(segments ordered by demand-rate quartile, then price tercile).",
            f"MIP: {sol['segments']} segments x {len(cfg.service_grid)} levels = {sol['binary_variables']} binary "
            f"variables, PuLP + CBC; the whole scenario (fold simulations + solve + hold-out simulation) took "
            f"{op['seconds']:.1f} s.",
            f"Cost assumptions (M5 has no cost data): holding {cfg.holding_rate_per_year:.0%} of price per year, "
            f"a lost sale costs {cfg.gross_margin:.0%} of price.", ""]

    out += ["**What-if: lead time x service level** (uniform plan; fill rate / avg stock value / holding + lost margin)", "",
            "| Lead time | " + " | ".join(f"service {s:.0%}" for s in (0.90, 0.95, 0.98)) + " |", "|---|---|---|---|"]
    for lead in (3, 7, 14):
        cells = []
        for sl in (0.90, 0.95, 0.98):
            r = find(lead, sl, "uniform")
            cells.append(f"{pct(r['sim_fill_rate'])} / {money(r['sim_avg_stock_value'])} / {money(r['sim_total_cost'])}")
        out.append(f"| {lead} days | " + " | ".join(cells) + " |")
    wins = sum(find(lead, sl, "optimised")["sim_total_cost"] < find(lead, sl, "uniform")["sim_total_cost"]
               for lead in (3, 7, 14) for sl in (0.90, 0.95, 0.98))
    out += ["", f"The MIP plan has the lower hold-out cost in {wins} of 9 settings "
                f"(full table: `artifacts/results/replenishment.json`)."]
    out.append("")

    import pyspark
    out += ["**Run time** (local PySpark, " + f"{platform.machine()}, {os.cpu_count()} cores, "
            f"PySpark {pyspark.__version__})", "", "| Stage | Seconds |", "|---|---|"]
    for k, v in tim.items():
        out.append(f"| {k.removesuffix('_s').replace('_', ' ')} | {v:,.0f} |")
    summary = {
        "date": date.today().isoformat(),
        "series": kept["series"],
        "wape": {f"{s}/{k}": o[(s, k)]["wape"] for s in ("backtest", "holdout") for k in MODEL_NAMES},
        "bias": {f"{s}/{k}": o[(s, k)]["bias"] for s in ("backtest", "holdout") for k in MODEL_NAMES},
        "replenishment_default": {"uniform": u, "optimised": op},
        "mip_wins_of_9": wins,
        "timings": tim,
    }
    return "\n".join(out) + "\n", summary


def update_readme(block: str) -> None:
    readme = ROOT / "README.md"
    text = readme.read_text()
    pattern = re.compile(r"(<!-- RESULTS:START -->\n).*?(<!-- RESULTS:END -->)", re.S)
    if not pattern.search(text):
        raise SystemExit("README.md has no RESULTS markers")
    readme.write_text(pattern.sub(lambda mt: mt.group(1) + block + mt.group(2), text))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true", help="run the full pipeline first")
    args = ap.parse_args()
    cfg = load_config()
    if args.rerun:
        from retail_forecast.pipeline import run_all

        run_all(cfg)
    md, summary = tables(load(cfg), cfg)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "results.md").write_text("# Results\n\n" + md)
    (ROOT / "reports" / "results.json").write_text(json.dumps(summary, indent=2, default=str))
    update_readme(md)
    print(md)


if __name__ == "__main__":
    main()
