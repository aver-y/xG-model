import json

import pandas as pd
import pytest

from openxg import build, config, matches

# Small, fixed set of dev matches (none from the final test set). Chosen to cover:
FIXTURE_MATCH_IDS = {
    7582: "WC 2018 Spain-Russia: own goal, extra time, penalty shoot-out",
    3794686: "Euro 2020 Croatia-Spain 3-5: own goal, extra time, 360",
    7530: "WC 2018 France-Australia: own goal and a penalty",
    68357: "WWC 2019 Norway-Australia: women's, shoot-out",
    7430: "NWSL 2018: women's, integer (fidelity 1) coordinates, like WC 2018",
    68313: "La Liga 2004/05 Barcelona-Osasuna: single-team season",
    3895052: "Bundesliga 2023/24 Leverkusen-Leipzig: recent, 360",
}

requires_raw = pytest.mark.skipif(not config.RAW.exists(), reason=f"open data not found at {config.RAW}")
requires_built = pytest.mark.skipif(
    not config.SHOTS_DEV.exists(), reason="shot tables not built; run `python -m openxg shots`"
)


@pytest.fixture(scope="session")
def match_table() -> pd.DataFrame:
    if config.MATCHES.exists():
        return pd.read_parquet(config.MATCHES)
    return matches.build_matches()


@pytest.fixture(scope="session")
def fixture_tables(fixture_matches):
    """(shots, freeze_frames) for every fixture match, concatenated in fixture order."""
    from openxg.shots import freeze_frames_from_events, shots_from_events

    shots = pd.concat([shots_from_events(e, m) for e, m, _ in fixture_matches.values()], ignore_index=True)
    ff = pd.concat([freeze_frames_from_events(e) for e, _, _ in fixture_matches.values()], ignore_index=True)
    return shots, ff


@pytest.fixture(scope="session")
def fixture_matches(match_table):
    """{match_id: (kloppy events, match meta, raw event dicts)} for the fixture matches."""
    if not config.RAW.exists():
        pytest.skip(f"open data not found at {config.RAW}")
    rows = match_table.set_index("match_id").loc[list(FIXTURE_MATCH_IDS)].reset_index()
    assert not rows["is_final_test"].any(), "fixtures must come from dev data"
    out = {}
    for meta in rows.to_dict("records"):
        mid = meta["match_id"]
        raw = json.loads((config.RAW / "events" / f"{mid}.json").read_text(encoding="utf-8"))
        out[mid] = (build.load_events(mid), meta, raw)
    return out
