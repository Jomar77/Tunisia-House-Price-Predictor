# Tunisia House Price Predictor

A full-stack web application for predicting house prices in Tunisia using machine learning.

## 🏗️ Architecture

This project follows a **Hexagonal Architecture** (Ports & Adapters) pattern:

- **Frontend**: React + TypeScript + Vite + TanStack Query
- **Backend**: FastAPI (async) with hexagonal architecture
- **Model**: Safe artifact loading with Safetensors (no pickle)
- **Deployment Ready**: Containerizable, serverless-compatible

## 🚀 Quick Start

### Prerequisites

- Python 3.12
- Node.js 18+
- npm

### Backend Setup

```bash
# Install the API's locked dependencies (add requirements-ml.txt to retrain the model)
pip install -r requirements.txt

# Start the FastAPI server (from project root)
python -m uvicorn backend.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000` with interactive docs at `http://localhost:8000/docs`.

### Frontend Setup

```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

The frontend will be available at `http://localhost:5173`.

## 📁 Project Structure

**Organized & Clean**: This repository follows clear separation of concerns with all files in logical folders.

### Quick Overview

```
├── backend/                  # FastAPI backend (hexagonal architecture)
│   ├── domain/               # Core business logic
│   │   ├── predictor.py      # Prediction service
│   │   └── vectorizer.py     # Feature vectorization
│   ├── adapters/             # External interfaces
│   │   ├── api/              # FastAPI routes & schemas
│   │   └── inference/        # Model loading (Safetensors)
│   └── main.py               # Application entry point
├── frontend/                 # React + TypeScript + Vite SPA
│   ├── src/
│   │   ├── api/              # API client (native fetch)
│   │   ├── components/       # React components
│   │   ├── hooks/            # Custom hooks (TanStack Query)
│   │   └── App.tsx           # Main app component
│   └── package.json
├── artifacts/                # Exported model artifacts (canonical location)
│   ├── columns.json          # Feature schema (source of truth)
│   ├── model_metadata.json   # Model training metadata
│   ├── metrics.json          # Baseline vs new model on the same honest test set (#10)
│   └── tunisia_home_prices_model.safetensors  # Model weights
├── ml/                       # Training side (not shipped in the API image)
│   ├── train.py              # Training pipeline: python -m ml.train
│   ├── notebooks/main.ipynb  # Exploration only
│   ├── data/data.csv         # Training data
│   ├── scripts/              # verify_export.py (export parity), dataScrape.py (legacy)
│   ├── monitoring/           # SQL drift checks
│   └── images/heatmap.png    # Generated visualization
├── docs/                     # MASTER_TEST_PLAN.md, IMPLEMENTATION_SUMMARY.md, IMPLEMENTATION_NOTES.md
└── tests/                    # Test suite (tests/loadtest/ holds the k6 script)
```


## 🔧 Features

### Frontend
- ✨ Clean, responsive UI with real-time validation
- 📍 Dynamic location dropdown loaded from API
- 🔄 Loading states and error handling
- 💰 Formatted price predictions in the model's currency (EUR)

### Backend
- ⚡ Fast async API with automatic documentation
- 🛡️ Input validation with Pydantic
- 🎯 Hexagonal architecture for maintainability
- 🔒 Secure model loading with Safetensors (no pickle)
- 📊 Model metadata endpoint for UI configuration

### API Endpoints

- `POST /api/v1/predict` - Predict house price
- `GET /api/v1/metadata` - Get model info and supported locations
- `GET /api/v1/health` - Health check

## 📊 Dataset

The model is trained on Tunisian house price data. The backend uses the feature-vector contract driven by columns.json.

## 🧠 Model Training

One command rebuilds every artifact from `ml/data/data.csv`:

```sh
pip install -r requirements-ml.txt
python -m ml.train   # writes columns.json, model_metadata.json, metrics.json and the weights into artifacts/
```

`artifacts/metrics.json` also keeps a `references` list of offline-only scores on the same test rows, which a retrain carries over while the test set stays the same. TabPFN v2 is one: `pip install -r ml/requirements-tabpfn.txt` (brings PyTorch, laptop only) and `python -m ml.tabpfn_reference`. It isn't served.

Seeds are fixed, so two runs give byte-identical weights. `tests/test_train.py` checks that the committed artifacts match a fresh run, so rerun the script after any change under `ml/`. The notebook is for exploration only.

## 🔐 Security & Best Practices

- ✅ No pickle files (uses Safetensors)
- ✅ Input validation on all endpoints
- ✅ CORS configured for development
- ✅ Type-safe with TypeScript and Pydantic
- ✅ Native fetch API (no external HTTP libraries in frontend)

## 🛠️ Development

### Running Tests

```bash
# Backend (if tests exist)
pytest

# Frontend (if tests exist)
cd frontend && npm test
```

### Building for Production

```bash
# Frontend
cd frontend
npm run build

# Backend - use production ASGI server
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

## 📝 Environment Variables

### Frontend (.env, dev only)
```env
VITE_API_URL=http://localhost:8000/api/v1
```

Production builds ignore `VITE_API_URL` and call `/api/v1` on their own origin, which `frontend/vercel.json` rewrites to the API.

## 🎯 Future Enhancements

Planned next steps include adding PostgreSQL-backed prediction logging and a dedicated feedback endpoint, extending the retraining pipeline, and evaluating additional models such as Random Forest and XGBoost while preserving the existing inference contract.

## 📄 License

This repository is licensed under the MIT License. See the LICENSE file for more information.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a pull request or create an issue.

## Running on the homelab

`deploy/compose.example.yml` shows how the API runs on the host: a pinned image tag, a read-only root filesystem with a small `/tmp`, all capabilities dropped, memory and CPU limits, the readiness health check, and only the external `edge` network (no published ports). Copy it into the host's stack folder by hand, set the tag to the image you built, then `docker compose up -d`. Nothing in this repo deploys it automatically.
