PYTHON ?= .venv/bin/python
TORCH_INDEX := https://download.pytorch.org/whl/cpu
IMAGE := churn-ml-platform

.PHONY: install train test lint serve docker-build docker-run drift-demo

install:
	python3.11 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install torch==2.15.0 --index-url $(TORCH_INDEX)
	$(PYTHON) -m pip install -r requirements-dev.txt

train:
	$(PYTHON) -m src.train

test:
	$(PYTHON) -m pytest --cov=src --cov=api

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

serve:
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 8000:8000 $(IMAGE)

drift-demo:
	$(PYTHON) -m monitoring.simulate_drift
