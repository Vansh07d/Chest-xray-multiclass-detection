.PHONY: install test lint prepare cache grid report
install:
	pip install -e ".[dev]"
test:
	pytest
lint:
	ruff check cxr tests
prepare:
	cxr prepare --config configs/default.yaml
cache:
	cxr cache --config configs/default.yaml
grid:
	cxr grid --config configs/default.yaml --stage all
report:
	cxr report --config configs/default.yaml
