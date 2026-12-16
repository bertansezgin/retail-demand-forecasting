"""Command line: `retail-forecast all` runs the whole pipeline."""

from __future__ import annotations

import argparse
import json

from .config import load_config


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="retail-forecast")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch the M5 files into data/raw")
    sub.add_parser("all", help="download (if needed), prepare, profile, features, backtest, replenishment")
    sub.add_parser("replenish", help="re-run only the replenishment scenarios on existing forecasts")
    w = sub.add_parser("what-if", help="one replenishment scenario on existing forecasts")
    w.add_argument("--lead-time", type=int, default=None)
    w.add_argument("--service-level", type=float, default=None)
    w.add_argument("--policy", choices=["optimised", "uniform"], default="optimised")
    args = p.parse_args(argv)
    cfg = load_config()

    if args.cmd == "download":
        from .download import download_m5

        download_m5(cfg.raw_dir)
    elif args.cmd == "all":
        from .pipeline import run_all

        out = run_all(cfg)
        print(json.dumps(out["timings"], indent=2))
        print(f"results in {cfg.results_dir}")
    elif args.cmd == "replenish":
        from .pipeline import run_replenishment

        run_replenishment(cfg)
    elif args.cmd == "what-if":
        import pandas as pd

        from .replenish import what_if

        fc = pd.read_parquet(cfg.results_dir / "forecasts.parquet")
        res = what_if(fc, cfg, args.lead_time, args.service_level, args.policy)
        res.pop("_per_series")
        print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
