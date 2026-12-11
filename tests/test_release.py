"""The released package: predict API, weight metadata, mirror symmetry, generated model card."""

import numpy as np
import pytest

from openxg import config

needs_weights = pytest.mark.skipif(not (config.WEIGHTS / "lgbm_T2.json").exists(), reason="released weights not built")


@needs_weights
def test_predict_shot_matches_batch_and_handles_penalties(fixture_tables):
    from openxg.predict import predict_shot, predict_shots

    shots, ff = fixture_tables
    sample = shots[~shots["is_penalty"]].head(25)
    batch = predict_shots(sample, ff, "lgbm", "T2")
    for (_, row), b in zip(sample.iterrows(), batch):
        frame = ff[ff["shot_id"] == row["shot_id"]][["x", "y", "teammate", "is_keeper"]].to_dict("records")
        assert predict_shot(row.to_dict(), frame, "lgbm", "T2") == pytest.approx(b, abs=1e-12)
    pen = shots[shots["is_penalty"]].head(1)
    if len(pen):
        assert predict_shots(pen, ff, "lgbm", "T2")[0] == pytest.approx(0.767, abs=0.01)
    p = predict_shot({"x": 108.0, "y": 40.0, "gender": "male"}, [], "lgbm", "T0")
    assert 0 < p < 1


@needs_weights
def test_released_weights_have_complete_metadata():
    import json

    for stem in ("lgbm_T2", "logreg_T0", "lgbm_TR"):
        meta = json.loads((config.WEIGHTS / f"{stem}.json").read_text())
        for key in ("model", "calibrators", "penalty_rate", "n_train", "data_version", "config", "feature_set"):
            assert key in meta, (stem, key)
        assert set(meta["calibrators"]) == {"none", "platt", "isotonic"}
        assert meta["data_version"] == config.data_version()


@needs_weights
def test_released_models_are_exactly_mirror_symmetric(fixture_tables):
    from openxg.features import mirror
    from openxg.predict import RELEASED, predict_shots

    shots, ff = fixture_tables
    ms, mf = mirror(shots, ff)
    for model, fs in RELEASED:
        assert np.array_equal(predict_shots(shots, ff, model, fs), predict_shots(ms, mf, model, fs)), (model, fs)


def test_model_card_results_section_is_regenerated(tmp_path):
    """card.run replaces only the marked section, and is idempotent."""
    from openxg import card

    doc = tmp_path / "card.md"
    doc.write_text(f"# Card\n\nintro\n\n{card.START}\nstale\n{card.END}\n\noutro\n", encoding="utf-8")
    card.run(doc)
    first = doc.read_text(encoding="utf-8")
    assert first.startswith("# Card\n\nintro\n\n") and first.endswith("\n\noutro\n")
    assert "stale" not in first and "out of competition" in first
    card.run(doc)
    assert doc.read_text(encoding="utf-8") == first
    with pytest.raises(RuntimeError):
        (tmp_path / "bare.md").write_text("no markers", encoding="utf-8")
        card.run(tmp_path / "bare.md")
