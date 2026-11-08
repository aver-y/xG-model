import json

import pandas as pd
import pytest

from openxg import build, config, matches

# Small, fixed set of dev matches (none from the final test set). Chosen to cover:
FIXTURE_MATCH_IDS = {
    # filled in below once the data is inspected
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
