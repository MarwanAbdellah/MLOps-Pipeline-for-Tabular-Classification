# 🚀 MLOps Pipeline for Tabular Classification - End-to-End Model Deployment

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-teal.svg)](https://fastapi.tiangolo.com/)
[![ONNX](https://img.shields.io/badge/ONNX-Inference-grey.svg)](https://onnx.ai/)
[![Docker](https://img.shields.io/badge/Docker-Container-blue.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**MLOps Pipeline for Tabular Classification** is an end-to-end machine learning operations project that trains a deep neural network on tabular data, exports it to the ONNX format, and serves it through a FastAPI REST API inside a Docker container. The entire workflow is automated with GitHub Actions for continuous integration and deployment.

---

## ✨ Key Features

### 🎯 1. End-to-End MLOps Workflow
- Complete pipeline covering training, export, serving, and deployment of a tabular classification model.
- Model is built on the classic Titanic dataset, predicting passenger survival from seven engineered features.

### ⚡ 2. ONNX Model Export & Inference
- Trained PyTorch network is exported to an ONNX file via `torch.onnx.export`.
- Inference runs with the lightweight `onnxruntime` engine, producing probabilities and binary predictions.

### 🔍 3. FastAPI Serving Layer
- `app.py` exposes a `POST /predict` endpoint accepting a validated Pydantic request body.
- Predictions are computed by `Inference.py`, which loads the ONNX session and maps inputs to the expected feature order.

### 📊 4. Docker Containerization
- `Dockerfile` based on `python:3.11-slim` bundles the API with FastAPI, Uvicorn, ONNX, and ONNX Runtime.
- The service is exposed on port `8000` and started with Uvicorn on container launch.

### 🚀 5. CI/CD with GitHub Actions
- `.github/workflows/main.yml` builds the Docker image on every push to `main` and pushes it to Docker Hub.
- Uses Docker Buildx, BuildKit, and Docker Hub credentials stored as repository secrets.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Training Data] --> B[Train_classification.ipynb]
    B --> C[PyTorch DNN Model]
    C --> D[ONNX Export]
    D --> E[Inference.py / ONNX Runtime]
    E --> F[FastAPI App]
    F --> G[Docker Container :8000]
    H[GitHub Actions CI/CD] --> G
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Programming Language**: Python 3.11
- **Deep Learning**: PyTorch
- **Data Handling**: pandas, numpy

### Model Serving & Inference
- **API Framework**: FastAPI with Uvicorn and Pydantic
- **Model Inference**: ONNX, ONNX Runtime

### MLOps & Deployment
- **Containerization**: Docker
- **CI/CD**: GitHub Actions

### Data & Visualization
- **Libraries**: matplotlib, seaborn, scikit-learn

---

## 🚀 Getting Started

### Prerequisites
- **Python**: 3.11 or later
- **Docker**: Required for containerized deployment

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/MLOps-Pipeline-for-Tabular-Classification.git
cd MLOps-Pipeline-for-Tabular-Classification
```

### 2. Install Dependencies
```bash
python -m venv venv
```

- **Windows**: `venv\Scripts\activate`
- **macOS/Linux**: `source venv/bin/activate`

```bash
pip install -r requirements.txt
```

### 3. Build & Run with Docker
Build the Docker image:

```bash
docker build -t mlops_image .
```

Run the container:

```bash
docker run -di -p 8000:8000 --name mlops_image mlops_container
```

---

## 📏 Model Results

Scores on 179 test passengers. They were not used for training or for picking the best epoch.

| Accuracy | ROC-AUC | Survived precision | Survived recall | Survived F1 |
|---|---|---|---|---|
| 0.782 | 0.841 | 0.80 | 0.58 | 0.67 |

Always predicting "did not survive" would score 0.615. The test set is small, so expect a few points of difference on another split: over 10 random splits the same setup averaged 0.810 accuracy (standard deviation 0.029) and 0.846 ROC-AUC.

---

## 🧪 Testing & Verification

There are no automated tests in this repository. To verify the pipeline works end-to-end:

- Run `Inference.py` directly to confirm the ONNX session loads and returns a predicted class.
- Start the FastAPI app and send a `POST /predict` request with the seven required features to receive a survival prediction.
- After container startup, confirm the API responds on `http://localhost:8000`.

---

## 📁 Project Structure

```text
MLOps-Pipeline-for-Tabular-Classification/
├── app.py                        # FastAPI app exposing the /predict endpoint
├── Inference.py                  # ONNX inference logic using onnxruntime
├── Dockerfile                    # python:3.11-slim container for the API
├── requirements.txt              # Python dependencies
├── .github/workflows/main.yml    # CI/CD pipeline to build & push Docker image
├── models/
│   ├── titanic_model.onnx        # Trained model
│   └── scaler.json               # Age and Fare range from training, used by Inference.py
├── Notebooks/
│   └── Train_classification.ipynb  # EDA, model training & ONNX export
├── LICENSE                       # MIT License
├── .dockerignore
├── .gitattributes
├── .gitignore
└── README.md
```

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
