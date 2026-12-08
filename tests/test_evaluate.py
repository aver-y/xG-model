"""The evaluation tables end to end on synthetic held-out predictions (preregistration §5)."""

import numpy as np
import pandas as pd
import pytest


def test_evaluate_pipeline_on_synthetic_predictions(tmp_path):
    """score -> release rule -> tables, end to end on synthetic held-out predictions."""
    from openxg import evaluate

    rng = np.random.default_rng(6)
    n = 6000
    comp = np.repeat([1, 2, 3, 4], n // 4)
    eta = rng.normal(-2.2, 1.0, n) + 0.2 * (comp == 2)
    y = rng.random(n) < 1 / (1 + np.exp(-eta))
    attrs = pd.DataFrame({
        "shot_id": [f"s{i}" for i in range(n)], "match_id": np.arange(n) // 20, "competition_id": comp,
        "is_goal": y, "body_part": rng.choice(["Head", "Right Foot"], n), "gender": rng.choice(["male", "female"], n),
        "position_group": rng.choice(["FW", "MF", "DF"], n), "shot_type": "Open Play", "play_pattern": "Regular Play",
        "is_rebound": rng.random(n) < 0.1, "single_team": comp == 1,
        "distance": rng.uniform(2, 40, n), "angle": rng.uniform(0.05, 1.5, n),
    })
    rows = []
    for model, scale in (("good", 1.0), ("timid", 0.5)):
        for cal in ("none", "platt", "isotonic"):
            p = 1 / (1 + np.exp(-eta * scale))
            rows.append(pd.DataFrame({"shot_id": attrs["shot_id"], "match_id": attrs["match_id"],
                                      "competition_id": comp, "fold": comp.astype(str), "model": model,
                                      "feature_set": "S", "calibration": cal, "p": np.clip(p, 1e-6, 1 - 1e-6),
                                      "is_goal": y}))
    res = evaluate.score(pd.concat(rows), attrs, n_jobs=1)
    pooled = res["pooled"].set_index(["model", "calibration"])
    assert pooled.loc[("good", "none"), "re_beta_mean"] == pytest.approx(1, abs=0.15)
    assert pooled.loc[("timid", "none"), "re_beta_mean"] == pytest.approx(2, abs=0.3)
    assert len(res["by_competition"]) == 6 * 4
    assert {"header", "female", "long_range_gt25"} <= set(res["subgroups"]["subgroup"])
    rel = evaluate.release_calibrations(res, attrs, [("good", "S")])
    assert rel.iloc[0]["released"] == "none"  # identical calibrations: the simplest wins
    matches = pd.DataFrame({"competition_id": [1, 2, 3, 4], "competition_name": list("ABCD")})
    evaluate.write_tables(res, tmp_path, attrs, matches, forest_keys=[("good", "S", "none")])
    assert (tmp_path / "figures" / "forest_good_S_none.png").exists()
    assert (tmp_path / "metrics_by_competition.csv").exists()
