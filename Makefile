# Thin wrapper around the Python CLI, which is the real entry point (works without make).
PY ?= python

.PHONY: data matches split shots summary test all

data:
	$(PY) -m openxg data

matches:
	$(PY) -m openxg matches

split: matches
	$(PY) -m openxg split

shots: split
	$(PY) -m openxg shots

summary:
	$(PY) -m openxg summary

test:
	$(PY) -m pytest

all: data shots summary test
