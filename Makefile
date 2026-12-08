PYTHON ?= python3.11
VENV ?= .venv
PY := $(VENV)/bin/python
CONFIG ?= configs/tiny.yaml

.PHONY: install test data train-tiny all

install:
	test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e .

test:
	$(PY) -m pytest -q

# generate the data for $(CONFIG), for example: make data CONFIG=configs/s1m.yaml
data:
	$(PY) -m ledgergpt.data --config $(CONFIG)

# stops with a clear message until model.py is ported
train-tiny:
	$(PY) -m ledgergpt.data --config configs/tiny.yaml
	$(PY) -m ledgergpt.train --config configs/tiny.yaml

all: install test data train-tiny
