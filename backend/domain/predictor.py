"""
Domain service for house price prediction.
Orchestrates vectorization and model inference.
"""
import math
from typing import Protocol
import numpy as np


class EstimateOutOfRange(ValueError):
    """The model produced a price that cannot be right (not finite or not positive)."""


class InputOutOfRange(ValueError):
    """An input lies outside the range the model was trained on."""


class ModelPort(Protocol):
    """Port (interface) for model inference."""
    
    def predict(self, X: np.ndarray) -> float:
        """Predict from feature vector."""
        ...


class PricePredictorService:
    """
    Core domain service for predicting house prices.
    Pure business logic - no framework dependencies.
    """
    
    def __init__(self, model: ModelPort, vectorizer, metadata: dict | None = None, quality: dict | None = None):
        """
        Initialize predictor with model and vectorizer.
        
        Args:
            model: Model implementing ModelPort interface
            vectorizer: FeatureVectorizer instance
            metadata: Contents of model_metadata.json
            quality: Measured figures for this model from metrics.json, if known
        """
        self.model = model
        self.vectorizer = vectorizer
        self.metadata = metadata or {}
        self.quality = quality
        self.currency = self.metadata.get("currency", "EUR")
        # Per-feature {"min", "max"} from training (1st-99th percentile).
        # Missing for older artifacts: then only the sign checks below apply.
        self.input_ranges: dict = self.metadata.get("input_ranges", {})

    def _check_input_ranges(self, values: dict) -> None:
        for feature, value in values.items():
            r = self.input_ranges.get(feature)
            if r and not (r["min"] <= value <= r["max"]):
                raise InputOutOfRange(
                    f"{feature} must be between {r['min']:g} and {r['max']:g}, "
                    f"the range the model was trained on"
                )
    
    def _range(self, predicted_price: float) -> tuple[float | None, float | None]:
        """The 90% range (#13): the estimate scaled by stored quantiles of log residuals."""
        interval = self.metadata.get("price_interval") or {}
        low, high = interval.get("log_residual_low"), interval.get("log_residual_high")
        if low is None or high is None:
            return None, None
        return predicted_price * math.exp(low), predicted_price * math.exp(high)

    def predict_price(
        self,
        area: float,
        rooms: float,
        bathrooms: float,
        age: float,
        location: str
    ) -> dict:
        """
        Predict house price based on features.
        
        Args:
            area: House area in square meters
            rooms: Number of rooms
            bathrooms: Number of bathrooms
            age: Age of the house in years
            location: Location name
            
        Returns:
            Dictionary with prediction and metadata
            
        Raises:
            ValueError: If inputs are invalid
        """
        # Validate numeric inputs
        if area <= 0:
            raise ValueError("Area must be positive")
        if rooms <= 0:
            raise ValueError("Rooms must be positive")
        if bathrooms <= 0:
            raise ValueError("Bathrooms must be positive")
        if age < 0:
            raise ValueError("Age cannot be negative")
        self._check_input_ranges(
            {"area": area, "rooms": rooms, "bathrooms": bathrooms, "age": age}
        )
        
        # Vectorize inputs
        feature_vector = self.vectorizer.vectorize(
            area=area,
            rooms=rooms,
            bathrooms=bathrooms,
            age=age,
            location=location
        )
        
        # Get prediction from model
        predicted_price = self.model.predict(feature_vector)
        if not math.isfinite(predicted_price) or predicted_price <= 0:
            raise EstimateOutOfRange(
                "These inputs are outside what the model can estimate"
            )

        price_low, price_high = self._range(predicted_price)
        location_matched = location != "other" and location in self.vectorizer.feature_columns

        return {
            "predicted_price": predicted_price,
            "price_low": price_low,
            "price_high": price_high,
            "currency": self.currency,
            "location_used": location if location_matched else "other",
            "location_matched": location_matched,
            "inputs": {
                "area": area,
                "rooms": rooms,
                "bathrooms": bathrooms,
                "age": age,
                "location": location
            }
        }
    
    def get_supported_locations(self) -> list:
        """Get list of valid location names."""
        return self.vectorizer.get_supported_locations()
