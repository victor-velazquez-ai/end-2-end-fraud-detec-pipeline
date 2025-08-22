
PYTHON=python

.PHONY: train api dashboard test lint clean

train:
	$(PYTHON) -m src.pipelines.train_pipeline

api:
	uvicorn src.api.main:app --reload --port 8000

dashboard:
	streamlit run src/dashboard/app.py

test:
	pytest -q

lint:
	flake8 src tests

clean:
	rm -rf artifacts/* models/* data/processed/*
