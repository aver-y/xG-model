"""Command line: ``python -m openxg {data,matches,split,shots,summary,all}``."""

from __future__ import annotations

import argparse

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(prog="openxg")
    sub = parser.add_subparsers(dest="cmd", required=True)
    data = sub.add_parser("data", help="check out the open data at DATA_VERSION")
    data.add_argument("--with-360", action="store_true", help="also check out three-sixty/")
    sub.add_parser("matches", help="build the match manifest")
    split = sub.add_parser("split", help="write splits/final_test.csv (refuses to change it)")
    split.add_argument("--force", action="store_true")
    shots = sub.add_parser("shots", help="build shot / freeze-frame tables")
    shots.add_argument("-j", "--jobs", type=int, default=-1)
    sub.add_parser("summary", help="write reports/week1_summary.csv (dev only)")
    sub.add_parser("all", help="data, matches, split, shots, summary")
    args = parser.parse_args()

    from openxg import build, config, fetch, matches, summary

    if args.cmd in ("data", "all"):
        fetch.fetch(with_360=getattr(args, "with_360", False))
    if args.cmd in ("matches", "all"):
        m = matches.write_matches()
        print(f"{len(m)} matches in {m.groupby(['competition_id', 'season_id']).ngroups} competition-seasons")
    if args.cmd in ("split", "all"):
        s = matches.write_final_test_split(pd.read_parquet(config.MATCHES), force=getattr(args, "force", False))
        print(f"final test: {len(s)} matches -> {config.FINAL_TEST_CSV.relative_to(config.REPO_ROOT)}")
    if args.cmd in ("shots", "all"):
        fetch.verify()
        build.build(n_jobs=getattr(args, "jobs", -1))
    if args.cmd in ("summary", "all"):
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(summary.week1_summary())


if __name__ == "__main__":
    main()
