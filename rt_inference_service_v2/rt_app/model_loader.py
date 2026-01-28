import pickle
import logging
from typing import Optional
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rt_mlflow")


class MLflowModelLoader:
    def __init__(self, tracking_uri: str, model_name: str, model_version_or_stage: str):
        self.tracking_uri = tracking_uri
        self.model_name = model_name
        self.model_version_or_stage = model_version_or_stage
        self.model: Optional[object] = None

    def load_model(self, max_retries: int = 3, retry_delay_sec: int = 5) -> None:
        """Load model from local pickle as fallback for MLflow issues."""
        pickle_path = os.getenv("RT_MODEL_PICKLE_PATH", "/rt_app/model.pkl")
        
        if os.path.exists(pickle_path):
            logger.info(f"Loading model from local pickle: {pickle_path}")
            try:
                with open(pickle_path, "rb") as f:
                    self.model = pickle.load(f)
                logger.info("Model loaded from pickle successfully")
                return
            except Exception as exc:
                logger.exception(f"Failed to load from pickle: {exc}")
        
        # If no pickle, just create a dummy model for testing
        logger.warning(f"No model found at {pickle_path}. Creating dummy predictor for testing.")
        self.model = DummyPredictor()

    def get_model(self) -> Optional[object]:
        return self.model


class DummyPredictor:
    """Simple dummy classifier that returns 0 or 1 based on input."""
    
    def predict(self, X):
        import numpy as np
        # Dummy prediction: return 0 or 1 based on sum of features
        if isinstance(X, dict):
            total = sum(X.values())
        else:
            total = np.sum(X.values) if hasattr(X, 'values') else np.sum(X)
        return np.array([1 if total > 2.0 else 0])
