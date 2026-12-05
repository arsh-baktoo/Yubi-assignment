.PHONY: setup test bench run docker-build docker-run

PYTHON ?= python
PYTHONPATH := src

setup:
	uv sync --extra dev --frozen

test:
	PYTHONPATH=$(PYTHONPATH) uv run --frozen pytest

bench:
	PYTHONPATH=$(PYTHONPATH) uv run --frozen python -m bond_engine.benchmark

run:
	PYTHONPATH=$(PYTHONPATH) uv run --frozen python -m bond_engine.cli --run-all

docker-build:
	docker build -t yubi-bond-engine:latest .

docker-run: docker-build
	docker run --rm yubi-bond-engine:latest
