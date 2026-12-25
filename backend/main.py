"""
FastAPI application entry point.
Handles lifespan events (model loading), middleware, and route registration.
"""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from pathlib import Path
import hashlib
import json
import logging
from dotenv import load_dotenv

try:
    # Package mode (recommended): uvicorn backend.main:app
    from .adapters.inference.safetensors_model import SafetensorsLinearModel
    from .domain.vectorizer import FeatureVectorizer
    from .domain.predictor import PricePredictorService
    from .adapters.api import routes
except ImportError:
    # Script mode fallback: uvicorn main:app (cwd=backend)
    from adapters.inference.safetensors_model import SafetensorsLinearModel
    from domain.vectorizer import FeatureVectorizer
    from domain.predictor import PricePredictorService
    from adapters.api import routes


# Resolve runtime directories in a way that works for both layouts:
# 1) repo-root run: backend/main.py exists under <repo>/backend
# 2) backend-root deployment: main.py exists directly under app root
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent if APP_DIR.name == "backend" else APP_DIR


def _candidate_roots() -> list[Path]:
    """Return likely roots to probe for config and artifacts."""
    roots: list[Path] = [REPO_ROOT, APP_DIR, Path.cwd()]
    unique: list[Path] = []
    for root in roots:
        root = root.resolve()
        if root not in unique:
            unique.append(root)
    return unique


# Load .env early so CORS config sees DEV_MODE
for root in _candidate_roots():
    env_path = root / ".env"
    if env_path.exists():
        load_dotenv(env_path)
        break

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Global service instance (loaded at startup)
predictor_service: PricePredictorService = None


QUALITY_FIGURES = ("n_rows", "median_abs_pct_error", "mae", "share_within_20_pct")


def measured_quality(metrics: dict | None, served_sha256: str) -> dict | None:
    """Headline figures from metrics.json for the model being served (#22).

    None when there are no metrics, they don't parse, or they were measured on
    another model, so the page never shows numbers that don't belong to the
    weights in use. An unreadable file never stops the API from starting.
    """
    try:
        models = metrics["models"]
        candidate = models["candidate"]
        if candidate["weights_sha256"] != served_sha256:
            return None
        if not set(QUALITY_FIGURES) <= set(candidate["overall"] or {}):
            return None
        baseline = models.get("baseline") or {}
        return {
            "overall": candidate["overall"],
            # Left out when the baseline is these same weights: nothing was replaced.
            "baseline": baseline.get("overall") if baseline.get("weights_sha256") != served_sha256 else None,
            "n_train_rows": metrics["n_train_rows"],
            "test_rule": metrics["test_set"]["rule"],
            "n_test_rows_refused": metrics["test_set"]["n_rows_outside_input_ranges"],
            "currency": metrics["currency"],
        }
    except (KeyError, TypeError, AttributeError):
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.
    Loads model artifacts once at startup, cleans up on shutdown.
    """
    global predictor_service
    
    logger.info("🚀 Starting Tunisia House Price Predictor API...")

    def first_existing_artifact(*filenames: str) -> Path:
        """Resolve the first artifact that exists from a list of candidates."""
        last_error: FileNotFoundError | None = None
        for filename in filenames:
            try:
                return artifact_path(filename)
            except FileNotFoundError as exc:
                last_error = exc
        if last_error:
            raise last_error
        raise FileNotFoundError("No artifact candidates were provided")
    
    def artifact_path(filename: str) -> Path:
        """Resolve artifact path from ARTIFACTS_PATH and common project layouts."""
        candidates: list[Path] = []

        # Explicit override for container deployments.
        env_artifacts = os.getenv("ARTIFACTS_PATH")
        if env_artifacts:
            candidates.append(Path(env_artifacts) / filename)

        # Common layouts: <root>/artifacts/<file> or <root>/<file>.
        for root in _candidate_roots():
            candidates.append(root / "artifacts" / filename)
            candidates.append(root / filename)

        for candidate in candidates:
            if candidate.exists():
                return candidate

        checked = "\n".join(f"- {p}" for p in candidates)
        raise FileNotFoundError(
            f"Artifact '{filename}' not found. Checked:\n{checked}"
        )

    model_path = first_existing_artifact(
        "tunisia_home_prices_model.safetensors",
    )
    columns_path = artifact_path("columns.json")
    metadata_path = artifact_path("model_metadata.json")
    
    try:
        # Load columns.json (feature contract)
        logger.info(f"📋 Loading feature contract from {columns_path}")
        with open(columns_path, "r", encoding="utf-8") as f:
            columns_data = json.load(f)
        
        feature_columns = columns_data["data_columns"]
        numeric_features = columns_data["numeric_features"]
        
        logger.info(f"✅ Loaded {len(feature_columns)} features ({len(numeric_features)} numeric)")
        
        # Initialize vectorizer
        vectorizer = FeatureVectorizer(
            feature_columns=feature_columns,
            numeric_features=numeric_features
        )
        
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        # Load model from Safetensors
        logger.info(f"🧠 Loading model from {model_path}")
        model = SafetensorsLinearModel(target_transform=metadata.get("target_transform"))
        model.load(model_path)
        
        logger.info(f"✅ Model loaded: {model.get_feature_count()} features")

        try:
            with open(artifact_path("metrics.json"), "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except (OSError, ValueError):
            metrics = None
        quality = measured_quality(metrics, hashlib.sha256(model_path.read_bytes()).hexdigest())
        if quality is None:
            logger.warning("metrics.json is missing, unreadable or for another model; /metadata sends no quality")

        # Initialize predictor service
        predictor_service = PricePredictorService(
            model=model,
            vectorizer=vectorizer,
            metadata=metadata,
            quality=quality,
        )
        
        logger.info("✨ API ready to serve predictions!")
        
        yield  # Application runs here
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize application: {e}")
        raise
    
    finally:
        # Cleanup (if needed)
        logger.info("🛑 Shutting down...")


# Create FastAPI application
app = FastAPI(
    title="Tunisia House Price Predictor API",
    description="Predict house prices in Tunisia using safe Safetensors artifacts",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)



# Add CORS middleware (for development - tighten in production)
def _parse_csv_env(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


# CORS configuration
# - In production, set CORS_ALLOW_ORIGINS to your frontend URL(s) (comma-separated).
# - DEV_MODE=true keeps local dev defaults.
cors_allow_origins = _parse_csv_env(os.getenv("CORS_ALLOW_ORIGINS"))
if not cors_allow_origins:
    cors_allow_origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_allow_origins,
    allow_credentials=False,  # the API uses no cookies or auth headers
    allow_methods=["*"],
    allow_headers=["*"],
)


# Include API routes
app.include_router(routes.router)


# Platform liveness endpoint (does not depend on model readiness)
@app.get("/health", tags=["health"])
async def liveness_check() -> dict:
    """Liveness probe: answers before the model loads. Docker's HEALTHCHECK uses readiness."""
    return {
        "status": "ok",
        "service": "tunisia-house-price-predictor"
    }


# Root endpoint
@app.get("/", tags=["root"])
async def root():
    """Root endpoint - API information."""
    return {
        "service": "Tunisia House Price Predictor",
        "version": "1.0.0",
        "docs": "/docs",
        "liveness": "/health",
        "readiness": "/api/v1/health"
    }


# Serve React frontend static files (production build).
# Must be mounted LAST so API routes and the root endpoint above take priority.
# html=True enables SPA fallback: unknown paths return index.html.
_frontend_dist = REPO_ROOT / "frontend" / "dist"
if _frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="static")
    logger.info(f"🌐 Serving frontend from {_frontend_dist}")
else:
    logger.info("ℹ️  Frontend dist not found — running in API-only mode")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
