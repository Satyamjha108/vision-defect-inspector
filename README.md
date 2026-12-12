# Vision Defect Inspector

A real-time **Computer Vision & MLOps** defect detection service built with **Python 3.11+**, **FastAPI**, **ONNX Runtime**, **NumPy/Pillow**, and **Docker**.

---

## Architecture

```mermaid
flowchart LR
    A[Image Upload] --> B[DefectDetector]
    B -->|ONNX Model Present| C[ONNX Runtime CPU]
    B -->|Zero-Setup Fallback| D[Z-Score Anomaly CV]
    C --> E[Bounding Boxes + Labels]
    D --> E
    E --> F[JSON + Annotated PNG]
```

---

## Key Features

- **Dual Inference Engine:** Uses `onnxruntime` when an exported `.onnx` model is mounted, with a fast NumPy/Pillow morphological anomaly detector fallback (`app/detector.py`).
- **REST API Endpoints:** `POST /inspect` returns bounding-box JSON + base64 annotated PNG; `POST /inspect/image` streams the annotated PNG directly (`app/main.py`).
- **Training & Evaluation Notebook:** `notebooks/train_eval.ipynb` tracks mAP@50 curves, confusion matrices, and sample predictions.

---

## Project Structure

```text
├── .github/workflows/
│   └── ci.yml             # ruff + pytest CI
├── app/
│   ├── __init__.py
│   ├── annotator.py       # Bounding-box & label renderer
│   ├── detector.py        # ONNX Runtime + CV anomaly detector
│   └── main.py            # FastAPI upload & inspection API
├── notebooks/
│   └── train_eval.ipynb   # mAP@50 & confusion matrix notebook
├── tests/
│   └── test_api.py        # Detector & FastAPI integration tests
├── Dockerfile
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload
pytest -v
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.

---

## Visual Architecture & Reproducible Benchmarks

![Architecture Diagram](assets/architecture.svg)

![Benchmark Output](assets/demo_output.svg)

```bash
python scripts/benchmark.py   # regenerates benchmarks/results.json
```
