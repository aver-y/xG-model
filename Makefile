# Thin wrapper around the Python CLI, which is the real entry point (works without make).
PY ?= python

.PHONY: data matches split shots summary features threesixty train evaluate study360 robustness sanity stability speed test all

data:
	$(PY) -m openxg data --with-360

matches:
	$(PY) -m openxg matches

split: matches
	$(PY) -m openxg split

shots: split
	$(PY) -m openxg shots

summary features threesixty train evaluate study360 robustness sanity stability speed:
	$(PY) -m openxg $@

test:
	$(PY) -m pytest

all:
	$(PY) -m openxg all
	$(PY) -m pytest
