.PHONY: install run test evals docker
install:
	pip install -r requirements-dev.txt
run:
	uvicorn app.main:app --reload
test:
	python -m pytest -q
evals:
	python scripts/run_evals.py
docker:
	docker compose up --build
