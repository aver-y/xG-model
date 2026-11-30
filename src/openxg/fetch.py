"""Check out the StatsBomb open data at the exact commit in DATA_VERSION.

Uses a shallow, blobless, sparse clone so only the folders we need are downloaded.
Git object IDs are content hashes, so a clean ``git status`` at the pinned commit
is our integrity check; ``raw_manifest.tsv`` records the blob hash of every file.
"""

from __future__ import annotations

import subprocess

from openxg import config

SPARSE_PATHS = ["data/competitions.json", "data/matches/", "data/events/", "data/lineups/"]
THREE_SIXTY = "data/three-sixty/"


def _git(*args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(config.RAW_REPO), *args], check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def fetch(with_360: bool = False) -> None:
    sha = config.data_version()
    # Never drop 360 files that are already checked out: later stages (T3, robustness) need them.
    with_360 = with_360 or config.RAW_360.exists()
    paths = SPARSE_PATHS + ([THREE_SIXTY] if with_360 else [])
    if not (config.RAW_REPO / ".git").exists():
        config.RAW_REPO.mkdir(parents=True, exist_ok=True)
        _git("init", "-q")
        _git("remote", "add", "origin", config.OPEN_DATA_URL)
        _git("config", "core.autocrlf", "false")
    _git("sparse-checkout", "set", "--no-cone", *paths)
    if _head() != sha:
        print(f"fetching open-data @ {sha[:10]} (this downloads several GB the first time)")
        _git("fetch", "--depth", "1", "--filter=blob:none", "origin", sha)
        _git("checkout", "-q", "--detach", sha)
    verify()
    _write_manifest(paths)


def _head() -> str | None:
    try:
        return _git("rev-parse", "--verify", "-q", "HEAD")
    except subprocess.CalledProcessError:
        return None


def verify() -> None:
    sha = config.data_version()
    head = _head()
    if head != sha:
        raise RuntimeError(f"open-data is at {head}, DATA_VERSION says {sha}; run `python -m openxg data`")
    dirty = _git("status", "--porcelain")
    if dirty:
        raise RuntimeError(f"open-data working tree has local changes:\n{dirty[:2000]}")


def _write_manifest(paths: list[str]) -> None:
    """Blob hash of every checked-out file (events, lineups, matches and, if fetched, 360)."""
    listing = _git("ls-tree", "-r", "HEAD", "--", *paths)
    rows = (line.split(None, 3) for line in listing.splitlines())
    (config.DATA_DIR / "raw_manifest.tsv").write_text(
        "".join(f"{obj}\t{path}\n" for _mode, _type, obj, path in rows)
    )
