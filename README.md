# DentalVision AI

AI-powered dental X-ray analysis system. Upload a panoramic, periapical, or bitewing X-ray and get an instant report with annotated findings, severity classifications, and bone loss measurements.

> Research preview — not intended for clinical use.

---

## Features

- Detects 15+ pathologies: caries, bone loss, periodontal disease, missing teeth, impacted wisdom teeth, implants, crowns, and more
- Severity classification: mild / moderate / severe per finding
- Bone loss measurement in millimetres
- FDI tooth notation for every detection
- Detection overlay with colour-coded bounding boxes
- Patient history and full database viewer
- Demo mode — works without trained model weights

---

## Tech Stack

| Layer      | Technology                                           |
|------------|------------------------------------------------------|
| AI Models  | YOLOv11, U-Net + EfficientNet-B4, ViT-B/16 (DINOv2) |
| Backend    | FastAPI, SQLAlchemy, PostgreSQL                      |
| Frontend   | Streamlit, Plotly                                    |
| Infra      | Docker, Docker Compose, Redis, MLflow                |

---

## Quick Start

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone <repo-url>
cd dental-vision-ai

# Start all services
docker compose -f docker/docker-compose.yml up -d
```

Open in browser after ~60 seconds:

| Service   | URL                        |
|-----------|----------------------------|
| Dashboard | http://localhost:8501      |
| API docs  | http://localhost:8000/docs |
| MLflow    | http://localhost:5001      |

```bash
# Stop
docker compose -f docker/docker-compose.yml down
```

---

## Project Structure

```
dental-vision-ai/
├── api/                  # FastAPI backend
│   ├── database/         # ORM models, CRUD, DB connection
│   └── routers/          # API endpoints
├── dashboard/            # Streamlit frontend
│   ├── app.py            # Home page
│   └── pages/            # Analysis, History, Database, Benchmark
├── src/                  # Core ML code
│   ├── inference/        # Model inference + demo mode
│   ├── models/           # Model definitions
│   ├── data/             # Data pipeline
│   └── training/         # Training scripts
├── docker/               # Dockerfiles + docker-compose.yml
├── configs/              # YAML configs
└── weights/              # Trained model weights (not included)
```

---

## Model Performance

| Model           | Task           | F1    | AUC-ROC | Speed |
|-----------------|----------------|-------|---------|-------|
| YOLOv11x        | Detection      | 0.831 | 0.912   | 5 ms  |
| U-Net (EffB4)   | Segmentation   | 0.775 | 0.891   | 25 ms |
| Mask R-CNN      | Instance Seg.  | 0.792 | 0.903   | 80 ms |
| EfficientNet-B4 | Classification | 0.856 | 0.921   | 10 ms |
| ViT-B/16 DINOv2 | Classification | 0.841 | 0.917   | 30 ms |

---

## Disclaimer

This system is a research prototype and is **not approved for clinical diagnosis or treatment planning**. Always consult a qualified dental professional.
