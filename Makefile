PYTHON ?= python
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
.PHONY: setup data features train evaluate dashboard serve test lint parity benchmark all
setup:
	$(PYTHON) -m pip install -r requirements.lock
data:
	$(PYTHON) -m fraudpulse.ingest
features:
	$(PYTHON) -m fraudpulse.features
train:
	$(PYTHON) -m fraudpulse.train
evaluate:
	$(PYTHON) -m fraudpulse.evaluate
	$(PYTHON) -m fraudpulse.plots
dashboard:
	$(PYTHON) -m fraudpulse.dashboard
test:
	$(PYTHON) -m pytest -q
lint:
	$(PYTHON) -m ruff check
	$(PYTHON) -m ruff format --check
serve:
	$(PYTHON) -m uvicorn fraudpulse.service:app --no-access-log
parity:
	$(PYTHON) -m fraudpulse.parity
benchmark:
	$(PYTHON) -m fraudpulse.benchmark --seed
all:
	$(MAKE) data features train evaluate parity dashboard -j1
