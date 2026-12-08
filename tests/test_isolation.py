"""The locked test set stays locked (preregistration §1, §10)."""

import re

from openxg import config

# Code that may touch data/locked/: pipeline builders, the loaders, path definitions, final.py.
ALLOWED = {"build.py", "features.py", "threesixty.py", "io.py", "config.py", "final.py"}
PATTERN = re.compile(r"final\s*=\s*True|\bLOCKED\b|_TEST\b|data/locked")


def test_only_allowed_modules_reference_the_locked_set():
    src = config.REPO_ROOT / "src" / "openxg"
    offenders = []
    for path in sorted(src.glob("*.py")):
        if path.name in ALLOWED:
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if PATTERN.search(line):
                offenders.append(f"{path.name}:{i}: {line.strip()}")
    assert not offenders, "locked test set referenced outside the allowed modules:\n" + "\n".join(offenders)


def test_builders_only_print_counts_for_the_test_side():
    """Builder code paths that read locked tables print row counts, nothing else."""
    for name in ("features.py", "threesixty.py"):
        text = (config.REPO_ROOT / "src" / "openxg" / name).read_text(encoding="utf-8")
        for line in text.splitlines():
            if "print(" in line and ("test" in line or "locked" in line):
                assert re.search(r"rows|unreadable", line), f"{name}: {line.strip()}"
