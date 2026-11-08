"""Score state and labels, checked against a reference built from the raw JSON (no kloppy)."""

from openxg.shots import match_goals, shots_from_events

SHOOTOUT = 5


def reference(raw_events, home_id, away_id):
    """{shot_id: (score of shooting team, score of opponent) before the shot}, final score, shot ids."""
    goals = {home_id: 0, away_id: 0}
    before, shot_ids = {}, []
    for e in sorted(raw_events, key=lambda e: e["index"]):
        if e["period"] >= SHOOTOUT:
            continue
        kind, team = e["type"]["name"], e["team"]["id"]
        if kind == "Shot":
            opp = away_id if team == home_id else home_id
            before[e["id"]] = (goals[team], goals[opp])
            shot_ids.append(e["id"])
            if e["shot"]["outcome"]["name"] == "Goal":
                goals[team] += 1
        elif kind == "Own Goal For":  # recorded on the team that benefits
            goals[team] += 1
    return before, (goals[home_id], goals[away_id]), shot_ids


def test_score_state_matches_reference(fixture_matches):
    for mid, (events, meta, raw) in fixture_matches.items():
        shots = shots_from_events(events, meta)
        before, _, _ = reference(raw, meta["home_team_id"], meta["away_team_id"])
        got = dict(zip(shots["shot_id"], zip(shots["team_score_before"], shots["opp_score_before"])))
        assert got == before, f"match {mid}"


def test_every_shot_kept_once(fixture_matches):
    for mid, (events, meta, raw) in fixture_matches.items():
        _, _, shot_ids = reference(raw, meta["home_team_id"], meta["away_team_id"])
        assert shots_from_events(events, meta)["shot_id"].tolist() == shot_ids, f"match {mid}"


def test_goal_excluded_from_own_score_then_counted(fixture_matches):
    for events, meta, _ in fixture_matches.values():
        shots = shots_from_events(events, meta).reset_index(drop=True)
        for i, g in shots[shots["is_goal"]].iterrows():
            later = shots.iloc[i + 1:]
            same, other = later[later["team_id"] == g["team_id"]], later[later["team_id"] != g["team_id"]]
            if len(same):
                assert same.iloc[0]["team_score_before"] >= g["team_score_before"] + 1
            if len(other):
                assert other.iloc[0]["opp_score_before"] >= g["team_score_before"] + 1


def test_own_goal_fixture_is_covered(fixture_matches):
    assert any(
        e["type"]["name"] == "Own Goal For" and e["period"] < SHOOTOUT
        for _, _, raw in fixture_matches.values() for e in raw
    ), "add a fixture match with an own goal"


def test_fixture_scores_match_metadata(fixture_matches):
    for mid, (events, meta, raw) in fixture_matches.items():
        home, away = meta["home_team_id"], meta["away_team_id"]
        _, final, _ = reference(raw, home, away)
        tally = match_goals(events, meta)
        ours = tuple(tally[t]["shot_goals"] + tally[t]["own_goals_for"] for t in (home, away))
        assert ours == final, f"match {mid}: kloppy tally {ours} vs raw {final}"
        assert final == (meta["home_score"], meta["away_score"]), f"match {mid}: events vs matches.json"
