"""Command line: ``python -m openxg <command>``. ``all`` rebuilds every dev number.

``freeze`` and ``final-test`` are deliberately not part of ``all``: the final test is run
once, by the team, after the models are frozen (preregistration §10).
"""

from __future__ import annotations

import argparse

import pandas as pd

PIPELINE = ["data", "matches", "split", "shots", "summary", "features", "threesixty",
            "train", "evaluate", "study360", "robustness", "sanity", "stability", "speed", "card"]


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
    sub.add_parser("features", help="build feature sets T0-T2/TR (dev + locked test)")
    sub.add_parser("threesixty", help="build 360 frames and T3 features (dev + locked test)")
    train = sub.add_parser("train", help="nested LOCO tuning, calibration, predictions, released weights")
    train.add_argument("--kinds", nargs="+", default=None, help="logreg lgbm lgbm_free")
    train.add_argument("--sets", nargs="+", default=None, help="T0 T1 T2 TR")
    train.add_argument("-j", "--jobs", type=int, default=-1)
    sub.add_parser("evaluate", help="metrics, calibration, subgroups, StatsBomb comparison -> reports/eval")
    s360 = sub.add_parser("study360", help="T2 vs T3 on 360 shots -> reports/study360")
    s360.add_argument("-j", "--jobs", type=int, default=-1)
    rob = sub.add_parser("robustness", help="TR noise / occlusion / detection-error study -> reports/robustness")
    rob.add_argument("-j", "--jobs", type=int, default=-1)
    sub.add_parser("sanity", help="mirror test, xG surfaces, tight angles, ray check -> reports/sanity")
    sub.add_parser("stability", help="team-xG split-half stability -> reports/stability")
    sub.add_parser("speed", help="prediction latency and throughput -> reports/speed.csv")
    sub.add_parser("card", help="write the results section of reports/model_card.md from reports/")
    sub.add_parser("freeze", help="write weights/FROZEN.json (hashes + git commit)")
    final = sub.add_parser("final-test", help="score the frozen models on the locked test set, ONCE")
    final.add_argument("--confirm", action="store_true", help="required: this reads the locked test set")
    final.add_argument("--rerun-reason", default=None, help="needed to run a second time; logged")
    sub.add_parser("all", help=" -> ".join(PIPELINE))
    args = parser.parse_args()

    steps = PIPELINE if args.cmd == "all" else [args.cmd]
    jobs = getattr(args, "jobs", -1)

    from openxg import config

    for step in steps:
        if step == "data":
            from openxg import fetch

            fetch.fetch(with_360=getattr(args, "with_360", False) or args.cmd == "all")
        elif step == "matches":
            from openxg import matches

            m = matches.write_matches()
            print(f"{len(m)} matches in {m.groupby(['competition_id', 'season_id']).ngroups} competition-seasons")
        elif step == "split":
            from openxg import matches

            s = matches.write_final_test_split(pd.read_parquet(config.MATCHES), force=getattr(args, "force", False))
            print(f"final test: {len(s)} matches -> {config.FINAL_TEST_CSV.relative_to(config.REPO_ROOT)}")
        elif step == "shots":
            from openxg import build, fetch

            fetch.verify()
            build.build(n_jobs=jobs)
        elif step == "summary":
            from openxg import summary

            with pd.option_context("display.width", 200, "display.max_columns", 20):
                print(summary.week1_summary())
        elif step == "features":
            from openxg import features

            features.write_features()
        elif step == "threesixty":
            from openxg import threesixty

            threesixty.write_all()
        elif step == "train":
            from openxg import train

            train.run(kinds=getattr(args, "kinds", None), sets=getattr(args, "sets", None), n_jobs=jobs)
        elif step == "evaluate":
            from openxg import evaluate

            evaluate.run()
        elif step == "study360":
            from openxg import study360

            study360.run(n_jobs=jobs)
        elif step == "robustness":
            from openxg import robustness

            robustness.run(n_jobs=jobs)
        elif step == "sanity":
            from openxg import sanity

            sanity.run()
        elif step == "stability":
            from openxg import stability

            stability.run()
        elif step == "speed":
            from openxg import predict

            predict.benchmark()
        elif step == "card":
            from openxg import card

            card.run()
        elif step == "freeze":
            from openxg import final

            final.freeze()
        elif step == "final-test":
            from openxg import final

            final.run(confirm=args.confirm, rerun_reason=args.rerun_reason)


if __name__ == "__main__":
    main()
