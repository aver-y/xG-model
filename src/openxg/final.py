"""Freeze the released models and score them once on the locked final test (preregistration §10).

``freeze`` records the SHA-256 of every released weight file plus the git commit in
``weights/FROZEN.json``; the team commits it. ``run`` refuses to score:

- without ``--confirm``;
- if the weights no longer match the freeze manifest;
- on a dirty git tree;
- a second time, unless given ``--rerun-reason``, which is appended to
  ``reports/final/RERUNS.md``.

This module and the table builders are the only code that reads ``data/locked/``
(``tests/test_isolation.py`` enforces it). Nothing here tunes anything: every model,
calibrator and the StatsBomb Platt map are fitted on dev data only.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

from openxg import config, evaluate
from openxg.calibration import METHODS, Calibrator

TEST_360 = {(55, 282), (53, 315)}  # Euro 2024 and Women's Euro 2025: full 360 coverage
MAIN = [(k, s) for k in ("logreg", "lgbm") for s in ("T0", "T1", "T2", "TR")]
MODELS_360 = [(k, s) for k in ("logreg", "lgbm") for s in ("T2on360", "T3")]


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(config.REPO_ROOT), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def git_head() -> str:
    return _git("rev-parse", "HEAD")


def git_dirty() -> str:
    return _git("status", "--porcelain")


def weight_hashes() -> dict[str, str]:
    files = sorted(p for p in config.WEIGHTS.iterdir() if p.is_file() and p.name != config.FROZEN.name)
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def freeze() -> dict:
    manifest = {
        "frozen_at": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit_of_code": git_head(),
        "data_version": config.data_version(),
        "weights": weight_hashes(),
    }
    config.FROZEN.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"froze {len(manifest['weights'])} weight files -> {config.FROZEN}; commit it before the final test")
    return manifest


def check_ready(confirm: bool, rerun_reason: str | None) -> dict:
    if not confirm:
        raise SystemExit("final-test reads the locked test set and is run once; pass --confirm")
    if not config.FROZEN.exists():
        raise SystemExit("no freeze manifest; run `python -m openxg freeze` and commit it first")
    manifest = json.loads(config.FROZEN.read_text())
    if manifest["weights"] != weight_hashes():
        raise SystemExit("weights differ from weights/FROZEN.json; the models must not change after freezing")
    dirty = git_dirty()
    if dirty:
        raise SystemExit(f"git tree is dirty; commit first so the run is traceable:\n{dirty[:1000]}")
    marker = config.FINAL_REPORTS / "RUN.json"
    if marker.exists() and not rerun_reason:
        raise SystemExit(f"the final test already ran ({marker}); a rerun needs --rerun-reason")
    return manifest


def _predict(kind: str, fs: str, feats: pd.DataFrame, calibration: str) -> np.ndarray:
    from openxg.models import load_model

    model, cals, _ = load_model(config.WEIGHTS / f"{kind}_{fs}")
    return cals[calibration].transform(model.predict_proba(model.schema.encode(feats)))


def _rows(attrs, folds, model, fs, cal, p):
    return pd.DataFrame({"shot_id": attrs["shot_id"], "match_id": attrs["match_id"],
                         "competition_id": attrs["competition_id"], "fold": folds, "model": model,
                         "feature_set": fs, "calibration": cal, "p": p, "is_goal": attrs["is_goal"]})


def run(confirm: bool = False, rerun_reason: str | None = None) -> None:
    from openxg.io import load_matches, load_shots, load_statsbomb_xg

    manifest = check_ready(confirm, rerun_reason)
    out = config.FINAL_REPORTS
    out.mkdir(parents=True, exist_ok=True)

    shots = load_shots(final=True)
    feats = pd.read_parquet(config.FEATURES_TEST)
    if not feats["shot_id"].equals(shots["shot_id"]):
        raise RuntimeError("features_test is out of date; rerun `python -m openxg features`")
    keep = ~shots["is_penalty"].to_numpy()
    shots, feats = shots[keep].reset_index(drop=True), feats[keep].reset_index(drop=True)
    matches = load_matches()
    attrs = evaluate.attributes(shots, feats, matches)
    folds = shots["competition_id"].astype(str).to_numpy()
    sb = load_statsbomb_xg(final=True).set_index("shot_id").loc[shots["shot_id"], "statsbomb_xg"].to_numpy(float)

    dev = pd.read_parquet(config.SHOTS_DEV)
    dev = dev[~dev["is_penalty"]]
    dev_sb = pd.read_parquet(config.SBXG_DEV).set_index("shot_id").loc[dev["shot_id"], "statsbomb_xg"].to_numpy(float)
    sb_platt = Calibrator("platt").fit(dev_sb, dev["is_goal"].to_numpy())

    preds = [_rows(attrs, folds, k, s, c, _predict(k, s, feats, c)) for k, s in MAIN for c in METHODS]
    preds += [_rows(attrs, folds, "statsbomb", "-", "none", np.clip(sb, 1e-6, 1 - 1e-6)),
              _rows(attrs, folds, "statsbomb", "-", "platt", sb_platt.transform(sb)),
              _rows(attrs, folds, "constant", "-", "none", np.full(len(attrs), dev["is_goal"].mean()))]
    preds = pd.concat(preds, ignore_index=True)
    res = evaluate.score(preds, attrs)
    defaults = json.loads((config.WEIGHTS / "defaults.json").read_text())
    released = [(k, s, defaults[f"{k}_{s}"]) for k, s in MAIN]
    evaluate.write_tables(res, out, attrs, matches, forest_keys=released + [("statsbomb", "-", "none")])
    ref, sbk = ("logreg", "T0", "none"), ("statsbomb", "-", "none")
    pairs = [(k, ref) for k in res["keys"]] + [(k, sbk) for k in res["keys"]]
    evaluate.paired_table(res, attrs, pairs).round(6).to_csv(out / "paired.csv", index=False, lineterminator="\n")

    # 360 comparison (preregistration §6): Euro 2024 + Women's Euro 2025 shots with a 360 shot frame.
    t3 = pd.read_parquet(config.FEATURES360_TEST)
    in_360 = shots["shot_id"].isin(set(t3["shot_id"])).to_numpy() & np.array(
        [(c, s) in TEST_360 for c, s in zip(shots["competition_id"], shots["season_id"])])
    if in_360.any():
        s360 = shots[in_360].reset_index(drop=True)
        f360 = feats[in_360].reset_index(drop=True).merge(t3, on="shot_id", how="left", validate="one_to_one")
        a360 = evaluate.attributes(s360, f360, matches)
        fo360 = s360["competition_id"].astype(str).to_numpy()
        p360 = []
        for k, s in MODELS_360:
            for c in METHODS:
                p360.append(_rows(a360, fo360, k, {"T2on360": "T2_360"}.get(s, s), c, _predict(k, s, f360, c)))
        for c in METHODS:
            p360.append(_rows(a360, fo360, "lgbm", "T2_all_dev", c, _predict("lgbm", "T2", f360, c)))
        p360 = pd.concat(p360, ignore_index=True)
        r360 = evaluate.score(p360, a360)
        evaluate.write_tables(r360, out / "study360", a360, matches, figures=True)
        pairs = [((k, "T3", c), (k, "T2_360", c)) for k in ("logreg", "lgbm") for c in METHODS]
        evaluate.paired_table(r360, a360, pairs).round(6).to_csv(out / "study360" / "paired_T3_minus_T2.csv",
                                                                 index=False, lineterminator="\n")

    record = {"ran_at": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": git_head(),
              "frozen_manifest": manifest, "n_test_shots": int(len(attrs)), "n_360_shots": int(in_360.sum())}
    if rerun_reason:
        with (out / "RERUNS.md").open("a", encoding="utf-8") as fh:
            fh.write(f"- {record['ran_at']} at {record['git_commit'][:10]}: {rerun_reason}\n")
    (out / "RUN.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"final test scored on {len(attrs)} shots -> {out}")
