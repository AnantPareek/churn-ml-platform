PYTHON ?= .venv/bin/python
TORCH_INDEX := https://download.pytorch.org/whl/cpu
IMAGE := churn-ml-platform

.PHONY: install train test test-fast lint readme readme-check serve dashboard docker-build docker-run drift-demo drift-check

# Prefers uv (it fetches Python 3.11 itself); falls back to python3.11 + pip.
install:
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --python 3.11 --allow-existing .venv \
		&& uv pip install --python $(PYTHON) torch==2.15.0 --index-url $(TORCH_INDEX) \
		&& uv pip install --python $(PYTHON) -r requirements-dev.txt; \
	elif command -v python3.11 >/dev/null 2>&1; then \
		python3.11 -m venv .venv \
		&& $(PYTHON) -m pip install --upgrade pip \
		&& $(PYTHON) -m pip install torch==2.15.0 --index-url $(TORCH_INDEX) \
		&& $(PYTHON) -m pip install -r requirements-dev.txt; \
	else \
		echo "Need uv (brew install uv) or Python 3.11 on PATH"; exit 1; \
	fi

# Also refreshes the README table: latency changes on every run (machine noise), and a stale
# table fails `make readme-check` and the test suite.
train:
	$(PYTHON) -m src.train
	$(PYTHON) -m scripts.make_readme_table

test:
	$(PYTHON) -m pytest --cov=src --cov=api --cov=monitoring --cov=scripts

# Skips the end-to-end tests marked slow (they send hundreds of HTTP requests each).
test-fast:
	$(PYTHON) -m pytest -m "not slow"

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

readme:
	$(PYTHON) -m scripts.make_readme_table

readme-check:
	$(PYTHON) -m scripts.make_readme_table --check

serve:
	OMP_NUM_THREADS=1 $(PYTHON) -m uvicorn api.main:app --host 127.0.0.1 --port 8000

docker-build:
	@test -f artifacts/model_meta.json || { echo "artifacts/ is empty: run 'make train' first"; exit 1; }
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 127.0.0.1:8000:8000 $(IMAGE)

# Needs the API running (make serve); opens on http://127.0.0.1:8501.
dashboard:
	PYTHONPATH=. $(PYTHON) -m streamlit run monitoring/dashboard.py

drift-demo:
	$(PYTHON) -m monitoring.simulate_drift

# Needs data/raw/telco_churn.csv and artifacts/; not part of CI.
drift-check:
	$(PYTHON) -m scripts.check_drift
