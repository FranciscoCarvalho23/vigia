.PHONY: install samples app test test-all lint demo docker

install:
	pip install -r requirements.txt

samples:
	python scripts/download_samples.py

app:
	streamlit run app/streamlit_app.py

test:
	pytest -m "not slow"

test-all:
	pytest

lint:
	ruff check . && ruff format --check .

demo:
	python -m vigia.cli run --source data/videos/traffic.mp4 --config configs/traffic.json --out runs/traffic
	python -m vigia.cli run --source data/videos/pedestrians.avi --config configs/pedestrians.json --out runs/pedestrians

docker:
	docker build -t vigia . && docker run --rm -p 8501:8501 vigia
