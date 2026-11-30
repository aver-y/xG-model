"""StatsBomb 360 frames for shots and their key passes, and the T3 features.

Definitions: ``docs/features.md`` (T3 section). A raw 360 entry is
``{event_uuid, visible_area: [x1, y1, x2, y2, ...], freeze_frame: [{teammate, actor,
keeper, location}]}``. Unlike event freeze frames, 360 frames carry no player ids,
include the actor, and come with the polygon of pitch the camera could see.

Locations are moved into the shots' frame with the same per-match offset kloppy applied
to that match's shots (raw shot location minus kloppy shot location), so shot and frame
geometry always line up. ``tests/test_threesixty.py`` compares the result with kloppy's own
360 loader.

``write_all`` is a pipeline builder: like ``build.py`` and ``features.write_features`` it
may read ``data/locked/`` and transform it into other locked files, printing only counts.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

from openxg import config, geometry as geo
from openxg.features import T3_EXTRA, round_floats
from openxg.matches import final_test_ids

FRAME_COLUMNS = ["event_uuid", "shot_id", "kind", "x", "y", "teammate", "actor", "keeper"]
VISIBLE_COLUMNS = ["event_uuid", "shot_id", "kind", "polygon"]


def _raw_shot_locations(match_id: int) -> dict[str, tuple[float, float]]:
    events = json.loads((config.RAW / "events" / f"{match_id}.json").read_text(encoding="utf-8"))
    return {e["id"]: tuple(e["location"]) for e in events if e["type"]["name"] == "Shot"}


def match_offset(match_id: int, match_shots: pd.DataFrame) -> tuple[float, float]:
    """(dx, dy) = raw minus kloppy coordinates for this match's shots (constant per match)."""
    raw = _raw_shot_locations(match_id)
    s = match_shots.iloc[0]
    rx, ry = raw[s["shot_id"]]
    return float(rx - s["x"]), float(ry - s["y"])


class Unreadable360(Exception):
    """A 360 file that is not valid JSON at the pinned data commit."""


def frames_for_match(match_id: int, match_shots: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """360 frames and visible areas for this match's shots and key passes, in the shots' frame."""
    path = config.RAW_360 / f"{match_id}.json"
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise Unreadable360(f"{path.name}: {e}") from e
    dx, dy = match_offset(match_id, match_shots)
    wanted: dict[str, tuple[str, str]] = {sid: (sid, "shot") for sid in match_shots["shot_id"]}
    for sid, kp in zip(match_shots["shot_id"], match_shots["key_pass_id"]):
        if isinstance(kp, str):
            wanted.setdefault(kp, (sid, "key_pass"))
    frames, visible = [], []
    for e in entries:
        hit = wanted.get(e["event_uuid"])
        if hit is None:
            continue
        sid, kind = hit
        for p in e.get("freeze_frame") or []:
            frames.append((e["event_uuid"], sid, kind, p["location"][0] - dx, p["location"][1] - dy,
                           bool(p["teammate"]), bool(p["actor"]), bool(p["keeper"])))
        va = np.asarray(e.get("visible_area") or [], dtype=float)
        poly = np.column_stack([va[0::2] - dx, va[1::2] - dy]).ravel().tolist() if len(va) else []
        visible.append((e["event_uuid"], sid, kind, poly))
    return pd.DataFrame(frames, columns=FRAME_COLUMNS), pd.DataFrame(visible, columns=VISIBLE_COLUMNS)


def build_frames(shots: pd.DataFrame, match_ids) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Frames and visible areas for ``match_ids``; also the matches whose 360 file is unreadable.

    At DATA_VERSION one dev file (3845506, Women's Euro 2022) is truncated JSON in the
    source repository itself; such matches are left out of the 360 study (Amendment 1).
    """
    frames, visible, unreadable = [], [], []
    by_match = dict(tuple(shots.groupby("match_id", sort=False)))
    for mid in sorted(match_ids):
        if mid not in by_match or not (config.RAW_360 / f"{mid}.json").exists():
            continue
        try:
            f, v = frames_for_match(int(mid), by_match[mid])
        except Unreadable360:
            unreadable.append(int(mid))
            continue
        frames.append(f)
        visible.append(v)
    frames = [f for f in frames if len(f)]
    f = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FRAME_COLUMNS)
    f = f.astype({"x": float, "y": float, "teammate": bool, "actor": bool, "keeper": bool})
    v = pd.concat(visible, ignore_index=True) if visible else pd.DataFrame(columns=VISIBLE_COLUMNS)
    return f, v, unreadable


def triangle_grid(sx: float, sy: float, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Grid points A + u(B - A) + v(C - A) of the triangle shot A, low post B, high post C."""
    return np.column_stack([
        sx + (u + v) * (geo.GOAL_X - sx),
        sy + u * (geo.POST_LOW - sy) + v * (geo.POST_HIGH - sy),
    ])


def _path(poly) -> MplPath | None:
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    return MplPath(pts) if len(pts) >= 3 else None


def _visible_frac(path: MplPath | None, pts: np.ndarray) -> float:
    return float(path.contains_points(pts).mean()) if path is not None else 0.0


def t3_features(shots: pd.DataFrame, frames: pd.DataFrame, visible: pd.DataFrame) -> pd.DataFrame:
    """T3 columns for every shot that has a 360 *shot* frame, in ``shots`` order."""
    u, v = geo.grid_in_triangle(16)
    box = geo.box_grid()
    vis = {(r.shot_id, r.kind): r.polygon for r in visible.itertuples()}
    by_key = {k: g for k, g in frames.groupby(["shot_id", "kind"], sort=False)}
    rows = []
    for s in shots.itertuples():
        if (s.shot_id, "shot") not in vis:
            continue
        sx, sy = float(geo.clip_x(s.x)), float(s.y)
        tri = triangle_grid(sx, sy, u, v)
        shot_path = _path(vis[(s.shot_id, "shot")])
        f = by_key.get((s.shot_id, "shot"))
        if f is None:
            f = frames.iloc[0:0]
        others = f[~f["actor"]]
        opp = others[~others["teammate"]]
        opp_field = opp[~opp["keeper"]]
        in_tri = geo.in_triangle(opp_field["x"].to_numpy(float), opp_field["y"].to_numpy(float), sx, sy)
        row = {
            "shot_id": s.shot_id,
            "tri_visible_frac": _visible_frac(shot_path, tri),
            "box_visible_frac": _visible_frac(shot_path, box),
            "n_opp_in_tri_vis": float(np.sum(in_tri)),
            "n_opp_visible": float(len(opp)),
            "n_team_visible": float((others["teammate"]).sum()),
            "kp_frame_present": False, "kp_n_opp_goal_side": 0.0, "kp_n_opp_in_box": 0.0, "kp_box_visible_frac": 0.0,
        }
        kf = by_key.get((s.shot_id, "key_pass"))
        if kf is not None and kf["actor"].any():
            passer = kf[kf["actor"]].iloc[0]
            kopp = kf[~kf["teammate"] & ~kf["keeper"] & ~kf["actor"]]
            kx, ky = kopp["x"].to_numpy(float), kopp["y"].to_numpy(float)
            row.update({
                "kp_frame_present": True,
                "kp_n_opp_goal_side": float(np.sum(kx > passer["x"])),
                "kp_n_opp_in_box": float(np.sum(geo.in_box(kx, ky))),
                "kp_box_visible_frac": _visible_frac(_path(vis.get((s.shot_id, "key_pass"), [])), box),
            })
        rows.append(row)
    out = pd.DataFrame(rows, columns=["shot_id", *T3_EXTRA])
    return round_floats(out.astype({"kp_frame_present": bool}))


def freeze_frames_from_360(frames: pd.DataFrame) -> pd.DataFrame:
    """Shot-event 360 frames as an event-freeze-frame table (actor removed): the realistic
    broadcast condition of the robustness study (preregistration §7.2)."""
    f = frames[(frames["kind"] == "shot") & ~frames["actor"]]
    return pd.DataFrame({"shot_id": f["shot_id"].to_numpy(), "x": f["x"].to_numpy(float), "y": f["y"].to_numpy(float),
                         "teammate": f["teammate"].to_numpy(bool), "is_keeper": f["keeper"].to_numpy(bool)})


def mask_to_visible(freeze_frames: pd.DataFrame, visible: pd.DataFrame) -> pd.DataFrame:
    """Drop event-freeze-frame players outside each shot's 360 visible area (camera masks).

    Only shots that have a 360 shot frame are kept.
    """
    polys = {r.shot_id: r.polygon for r in visible[visible["kind"] == "shot"].itertuples()}
    ff = freeze_frames[freeze_frames["shot_id"].isin(polys)]
    keep = np.zeros(len(ff), dtype=bool)
    for sid, idx in ff.groupby("shot_id", sort=False).indices.items():
        path = _path(polys[sid])
        if path is not None:
            keep[idx] = path.contains_points(ff.iloc[idx][["x", "y"]].to_numpy(float))
    return ff[keep]


def write_all() -> None:
    """Build 360 frames and T3 features for dev, and (builder exception) for the locked test set."""
    t = time.perf_counter()
    if not config.RAW_360.exists():
        raise RuntimeError("no 360 data; run `python -m openxg data --with-360`")
    matches = pd.read_parquet(config.MATCHES)
    test_ids = final_test_ids()
    has = matches.loc[matches["has_360"], "match_id"]
    for part, shots_path, outs in (
        ("dev", config.SHOTS_DEV, (config.FRAMES360_DEV, config.VISIBLE360_DEV, config.FEATURES360_DEV)),
        ("test", config.SHOTS_TEST, (config.FRAMES360_TEST, config.VISIBLE360_TEST, config.FEATURES360_TEST)),
    ):
        ids = [m for m in has if (m in test_ids) == (part == "test")]
        shots = pd.read_parquet(shots_path)
        frames, visible, unreadable = build_frames(shots, ids)
        feats = t3_features(shots, frames, visible)
        frames.to_parquet(outs[0], index=False)
        visible.to_parquet(outs[1], index=False)
        feats.to_parquet(outs[2], index=False)
        if part == "dev":
            config.REPORTS.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"match_id": unreadable}).to_csv(
                config.REPORTS / "threesixty_unreadable.csv", index=False, lineterminator="\n")
            print(f"dev 360: {len(ids) - len(unreadable)} of {len(ids)} matches readable, "
                  f"{feats.shape[0]} shots with a 360 shot frame, "
                  f"{int(feats['kp_frame_present'].sum())} with a key-pass frame")
        else:
            print(f"test 360: {feats.shape[0]} rows, {len(unreadable)} unreadable files (locked)")
    print(f"360 built in {time.perf_counter() - t:.1f}s")
