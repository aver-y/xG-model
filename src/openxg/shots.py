"""Turn one match's kloppy events into shot rows and freeze-frame rows.

Rule for this module: every column is built from an explicit allowlist of fields
known *before* the shot. Nothing is copied from kloppy objects wholesale, because
kloppy shots also carry the end location (``result_coordinates``), StatsBomb's xG
(``statistics``) and links to the keeper's save (``related_event_ids``).

``shots_from_events`` must stay a pure function of the events it is given and the
events must be in file order: the truncation test rebuilds each shot from
``events[: i + 1]`` and expects an identical row.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
from kloppy.domain import Event, EventType, ShotResult

SHOOTOUT_PERIOD = 5

SHOT_COLUMNS = [
    # ids and context
    "shot_id", "match_id", "competition_id", "season_id", "gender",
    "team_id", "player_id", "position", "is_home",
    "period", "minute", "second", "timestamp_s", "event_index", "possession",
    # label and flags
    "is_goal", "is_penalty",
    # location (kloppy StatsBomb coordinates; attacking towards x=120, goal centre (120, 40))
    "x", "y",
    # pre-shot attributes annotated by StatsBomb
    "shot_type", "technique", "body_part", "first_time", "follows_dribble",
    "aerial_won", "open_goal", "one_on_one", "play_pattern", "under_pressure",
    # assist (from the key pass, which happens before the shot)
    "key_pass_id", "assist_type", "assist_style", "assist_height",
    # game state
    "team_score_before", "opp_score_before",
    # previous shot in the same possession (rebounds)
    "prev_shot_same_possession", "secs_since_prev_shot", "prev_shot_outcome",
    # freeze frame
    "has_freeze_frame", "n_freeze_frame",
]

FREEZE_COLUMNS = ["shot_id", "x", "y", "teammate", "is_keeper", "player_id", "position"]

# Fields that are only known after the shot. Tests assert none of these appear.
FORBIDDEN_COLUMNS = {
    "end_location", "end_x", "end_y", "end_z", "statsbomb_xg", "shot_execution_xg",
    "outcome", "result", "deflected", "saved_off_target", "saved_to_post", "redirect",
    "out", "duration", "related_events", "related_event_ids", "result_coordinates",
    "statistics", "goal_assist", "shot_assist", "obv_for_after", "obv_against_after",
}


def _name(d: dict | None, key: str) -> str | None:
    value = (d or {}).get(key)
    return value.get("name") if isinstance(value, dict) else None


def _is_shot(event: Event) -> bool:
    """A real StatsBomb shot (kloppy also emits own goals as ShotEvents)."""
    return event.event_type == EventType.SHOT and event.result != ShotResult.OWN_GOAL


def _scoring_team(event: Event, home_id: int, away_id: int) -> int | None:
    """Team credited with a goal by this event, or None. Shoot-outs don't count."""
    if event.event_type != EventType.SHOT or event.period.id >= SHOOTOUT_PERIOD:
        return None
    team = int(event.team.team_id)
    if event.result == ShotResult.GOAL:
        return team
    if event.result == ShotResult.OWN_GOAL:  # recorded on the conceding team
        return away_id if team == home_id else home_id
    return None


def _assist(key_pass: dict | None) -> dict[str, Any]:
    if key_pass is None:
        return {"assist_type": None, "assist_style": None, "assist_height": None}
    p = key_pass.get("pass", {})
    if p.get("cross"):
        style = "cross"
    elif p.get("through_ball") or _name(p, "technique") == "Through Ball":
        style = "through_ball"
    elif p.get("cut_back"):
        style = "cut_back"
    else:
        style = "other"
    pass_type = _name(p, "type")
    if pass_type in (None, "Interception", "Recovery"):
        pass_type = "Open Play"
    return {"assist_type": pass_type, "assist_style": style, "assist_height": _name(p, "height")}


def shots_from_events(events: Sequence[Event], match_meta: dict) -> pd.DataFrame:
    """One row per non-shoot-out shot in ``events`` (kloppy events in file order).

    ``match_meta`` needs match_id, competition_id, season_id, gender,
    home_team_id and away_team_id.
    """
    home_id, away_id = int(match_meta["home_team_id"]), int(match_meta["away_team_id"])
    goals = {home_id: 0, away_id: 0}
    passes: dict[str, dict] = {}
    prev: dict[str, Any] | None = None
    rows = []

    for event in events:
        raw = event.raw_event
        if event.event_type == EventType.PASS:
            passes[raw["id"]] = raw

        if _is_shot(event) and event.period.id < SHOOTOUT_PERIOD:
            shot = raw["shot"]
            team = int(event.team.team_id)
            period = event.period.id
            ts = event.timestamp.total_seconds()
            same_poss = prev is not None and prev["possession"] == raw["possession"] and prev["period"] == period
            key_pass_id = shot.get("key_pass_id")
            freeze = shot.get("freeze_frame") or []
            rows.append({
                "shot_id": raw["id"],
                "match_id": int(match_meta["match_id"]),
                "competition_id": int(match_meta["competition_id"]),
                "season_id": int(match_meta["season_id"]),
                "gender": match_meta["gender"],
                "team_id": team,
                "player_id": int(event.player.player_id) if event.player else None,
                "position": _name(raw, "position"),
                "is_home": team == home_id,
                "period": period,
                "minute": raw["minute"],
                "second": raw["second"],
                "timestamp_s": ts,
                "event_index": raw["index"],
                "possession": raw["possession"],
                "is_goal": event.result == ShotResult.GOAL,
                "is_penalty": _name(shot, "type") == "Penalty",
                "x": event.coordinates.x,
                "y": event.coordinates.y,
                "shot_type": _name(shot, "type"),
                "technique": _name(shot, "technique"),
                "body_part": _name(shot, "body_part"),
                "first_time": bool(shot.get("first_time", False)),
                "follows_dribble": bool(shot.get("follows_dribble", False)),
                "aerial_won": bool(shot.get("aerial_won", False)),
                "open_goal": bool(shot.get("open_goal", False)),
                "one_on_one": bool(shot.get("one_on_one", False)),
                "play_pattern": _name(raw, "play_pattern"),
                "under_pressure": bool(raw.get("under_pressure", False)),
                "key_pass_id": key_pass_id,
                **_assist(passes.get(key_pass_id) if key_pass_id else None),
                "team_score_before": goals[team],
                "opp_score_before": goals[away_id if team == home_id else home_id],
                "prev_shot_same_possession": same_poss,
                "secs_since_prev_shot": ts - prev["ts"] if same_poss else None,
                "prev_shot_outcome": prev["outcome"] if same_poss else None,
                "has_freeze_frame": len(freeze) > 0,
                "n_freeze_frame": len(freeze),
            })
            prev = {"possession": raw["possession"], "period": period, "ts": ts,
                    "outcome": _name(shot, "outcome")}

        scorer = _scoring_team(event, home_id, away_id)
        if scorer is not None:
            goals[scorer] += 1

    return pd.DataFrame(rows, columns=SHOT_COLUMNS).astype({"secs_since_prev_shot": "float64"})


def freeze_frames_from_events(events: Sequence[Event]) -> pd.DataFrame:
    """Long table of the players visible in each shot's event freeze frame.

    Raw StatsBomb locations are moved into kloppy's frame with the same offset
    kloppy applied to the shot itself, so shot and freeze frame always line up.
    """
    rows = []
    for event in events:
        if not (_is_shot(event) and event.period.id < SHOOTOUT_PERIOD):
            continue
        raw = event.raw_event
        dx = raw["location"][0] - event.coordinates.x
        dy = raw["location"][1] - event.coordinates.y
        for p in raw["shot"].get("freeze_frame") or []:
            rows.append({
                "shot_id": raw["id"],
                "x": p["location"][0] - dx,
                "y": p["location"][1] - dy,
                "teammate": bool(p["teammate"]),
                "is_keeper": _name(p, "position") == "Goalkeeper",
                "player_id": (p.get("player") or {}).get("id"),
                "position": _name(p, "position"),
            })
    return pd.DataFrame(rows, columns=FREEZE_COLUMNS).astype({"player_id": "Int64"})


def match_goals(events: Sequence[Event], match_meta: dict) -> dict[int, dict[str, int]]:
    """Goals per team split into shot goals and own goals received (periods 1-4)."""
    home_id, away_id = int(match_meta["home_team_id"]), int(match_meta["away_team_id"])
    tally = {t: {"shot_goals": 0, "own_goals_for": 0} for t in (home_id, away_id)}
    for event in events:
        scorer = _scoring_team(event, home_id, away_id)
        if scorer is not None:
            kind = "own_goals_for" if event.result == ShotResult.OWN_GOAL else "shot_goals"
            tally[scorer][kind] += 1
    return tally


def statsbomb_xg_from_events(events: Sequence[Event]) -> pd.DataFrame:
    """StatsBomb's own xG, kept out of the shot table and used only for comparison (O4)."""
    rows = [
        {"shot_id": e.raw_event["id"], "statsbomb_xg": e.raw_event["shot"].get("statsbomb_xg")}
        for e in events
        if _is_shot(e) and e.period.id < SHOOTOUT_PERIOD
    ]
    return pd.DataFrame(rows, columns=["shot_id", "statsbomb_xg"])
