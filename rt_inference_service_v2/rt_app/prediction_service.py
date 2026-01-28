import pandas as pd
import logging
from typing import Any, Dict, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rt_prediction")


class PredictionService:
    def __init__(self, model: Any):
        self.model = model
        logger.info("PredictionService initialized")

    def preprocess_data(self, data_dict: Dict[str, Any]) -> pd.DataFrame:
        df = pd.DataFrame([data_dict])
        logger.debug(f"Preprocessed data to DataFrame with columns={df.columns.tolist()}")
        return df

    def predict(self, preprocessed_data: pd.DataFrame) -> List[Any]:
        preds = self.model.predict(preprocessed_data)
        preds_list = preds.tolist()
        logger.debug(f"Predictions: {preds_list}")
        return preds_list

    def predict_proba(self, preprocessed_data: pd.DataFrame):
        if not hasattr(self.model, "predict_proba"):
            raise AttributeError("Model does not support predict_proba")
        probs = self.model.predict_proba(preprocessed_data)
        probs_list = probs.tolist()
        logger.debug(f"Prediction probabilities: {probs_list}")
        return probs_list
