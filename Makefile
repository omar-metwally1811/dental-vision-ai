.PHONY: install test lint docker-up docker-down api dashboard train-unet train-yolo

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	ruff check src/ api/ dashboard/ scripts/

docker-up:
	docker compose -f docker/docker-compose.yml up --build -d

docker-down:
	docker compose -f docker/docker-compose.yml down

api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	streamlit run dashboard/app.py --server.port 8501

train-unet:
	python scripts/train_model.py --model unet --config configs/unet_config.yaml

train-yolo:
	python scripts/train_model.py --model yolo --config configs/yolov11_config.yaml

export-onnx:
	python scripts/export_onnx.py --checkpoint checkpoints/best_model.pth --output models/unet_dental.onnx

preprocess:
	python scripts/preprocess_all.py

db-init:
	python -c "from api.database.models import Base; from api.database.connection import engine; Base.metadata.create_all(engine); print('DB initialized')"
