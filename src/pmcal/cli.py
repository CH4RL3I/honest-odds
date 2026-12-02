"""Command line interface: `pmcal fetch`, `pmcal analyze`, `pmcal forward ...`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_SAMPLE = Path("data/sample.parquet")
DEFAULT_RULE = Path("forward/rule.json")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="pmcal", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download resolved markets + price history, build the dataset")
    f.add_argument("--out", type=Path, default=Path("data/processed/full.parquet"))
    f.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    f.add_argument("--min-volume", type=float, default=20_000.0, help="minimum lifetime USD volume")
    f.add_argument(
        "--min-lifetime-days", type=float, default=31.0, help="min days from start to resolution"
    )
    f.add_argument("--sample", type=int, default=None, help="random subsample of eligible markets")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--max-pages", type=int, default=None, help="cap Gamma pages (debugging)")

    a = sub.add_parser("analyze", help="run the analysis and write figures + docs/results.md")
    a.add_argument("--data", type=Path, default=DEFAULT_SAMPLE)
    a.add_argument("--out-dir", type=Path, default=Path("docs"))

    fw = sub.add_parser("forward", help="pre-registered forward test of the 7-day rule (paper)")
    fsub = fw.add_subparsers(dest="fcmd", required=True)
    fz = fsub.add_parser("freeze", help="write the frozen rule file (refuses to overwrite)")
    fz.add_argument("--out", type=Path, default=DEFAULT_RULE)
    fz.add_argument("--data", type=Path, default=DEFAULT_SAMPLE)
    fz.add_argument("--results", type=Path, default=Path("docs/results.md"))
    for name, hlp in (
        ("pick", "log today's paper picks on live markets"),
        ("score", "settle logged picks whose markets have closed"),
        ("run", "score, then pick, in one run (what the daily workflow calls)"),
    ):
        p = fsub.add_parser(name, help=hlp)
        p.add_argument("--log-dir", type=Path, required=True)
        p.add_argument("--rule", type=Path, default=DEFAULT_RULE)
        p.add_argument("--dry-run", action="store_true", help="fetch and decide, write nothing")

    args = ap.parse_args(argv)
    if args.cmd == "forward":
        sys.exit(_forward(args))
    if args.cmd == "fetch":
        from .fetch import build_dataset

        df = build_dataset(
            args.raw_dir,
            args.min_volume,
            args.max_pages,
            args.min_lifetime_days,
            args.sample,
            args.seed,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.drop(columns=["t_res_dt"], errors="ignore").to_parquet(
            args.out, index=False, compression="zstd"
        )
        print(f"wrote {args.out}: {len(df):,} rows, {df['market_id'].nunique():,} markets")
    else:
        from .analyze import run

        run(args.data, args.out_dir)


def _forward(args) -> int:
    import json

    from .forward import ForwardError, freeze, run

    try:
        if args.fcmd == "freeze":
            rule = freeze(args.out, args.data, args.results)
            m = rule["mapping"]
            print(
                f"wrote {args.out}: intercept={m['intercept']:.6f} slope={m['slope']:.6f} "
                f"n={m['n']}"
            )
            return 0
        out = run(
            args.log_dir,
            args.rule,
            do_score=args.fcmd in ("score", "run"),
            do_pick=args.fcmd in ("pick", "run"),
            dry_run=args.dry_run,
        )
    except ForwardError as e:
        print(f"pmcal forward: error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out["stats"]))
    if args.dry_run:
        for p in out["new_picks"]:
            print(json.dumps(p))
        for r in out["new_results"]:
            print(json.dumps(r))
    return 0


if __name__ == "__main__":
    main()
