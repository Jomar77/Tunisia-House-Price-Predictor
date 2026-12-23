"""
FastAPI route handlers.
Primary adapter (driving) - HTTP interface.
"""
from fastapi import APIRouter, HTTPException, Depends
from .schemas import PredictionRequest, PredictionResponse, MetadataResponse, ErrorResponse
from typing import Annotated
import logging

try:
    # Package mode: backend.adapters.api.routes
    from ...domain.predictor import PricePredictorService, EstimateOutOfRange, InputOutOfRange
except ImportError:
    # Script mode fallback: adapters.api.routes
    from domain.predictor import PricePredictorService, EstimateOutOfRange, InputOutOfRange


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["predictions"])


# Dependency injection for predictor service
def get_predictor() -> PricePredictorService:
    """
    Get the predictor service instance.
    This will be replaced with proper DI container in main.py
    """
    try:
        from ...main import predictor_service
    except ImportError:
        from main import predictor_service
    if predictor_service is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")
    return predictor_service


PredictorDep = Annotated[PricePredictorService, Depends(get_predictor)]


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        422: {"model": ErrorResponse, "description": "Validation error, or inputs outside what the model can estimate"},
        503: {"model": ErrorResponse, "description": "Model not loaded yet"},
    },
    summary="Predict house price",
    description="Predict house price based on area, rooms, bathrooms, age, and location."
)
async def predict_price(
    request: PredictionRequest,
    predictor: PredictorDep
) -> PredictionResponse:
    """
    Predict house price endpoint.
    
    Returns predicted price in EUR based on input features.
    """
    try:
        result = predictor.predict_price(
            area=request.area,
            rooms=request.rooms,
            bathrooms=request.bathrooms,
            age=request.age,
            location=request.location
        )
        return PredictionResponse(**result)

    except (InputOutOfRange, EstimateOutOfRange) as e:
        raise HTTPException(status_code=422, detail=str(e))

    except ValueError as e:
        # Domain validation errors (unknown location, invalid values)
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception:
        # Unexpected errors: full detail goes to the log, not the client.
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")


@router.get(
    "/metadata",
    response_model=MetadataResponse,
    summary="Get model metadata",
    description="Returns model configuration, supported locations, and feature list."
)
async def get_metadata(predictor: PredictorDep) -> MetadataResponse:
    """
    Get model metadata endpoint.
    
    Returns information about the loaded model including:
    - Numeric features
    - Supported locations (excluding 'other' for UI)
    - Model version/timestamp
    - Feature count
    """
    metadata = predictor.metadata
    supported_locations = [
        loc for loc in predictor.get_supported_locations() if loc.lower() != "other"
    ]
    return MetadataResponse(
        numeric_features=metadata["numeric_features"],
        supported_locations=supported_locations,
        model_version=metadata["trained_at_utc"],
        n_features=metadata["n_features"],
        currency=predictor.currency,
        input_ranges=predictor.input_ranges,
        quality=predictor.quality,
    )


@router.get(
    "/health",
    summary="Health check",
    description="Check if the API is running and model is loaded."
)
async def health_check(predictor: PredictorDep) -> dict:
    """
    Health check endpoint.
    
    Returns 200 OK once the model is loaded, 503 before that.
    """
    return {
        "status": "healthy",
        "service": "tunisia-house-price-predictor",
        "model_loaded": True
    }
