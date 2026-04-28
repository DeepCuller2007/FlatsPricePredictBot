from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from typing import Any

import pandas as pd

from config import Settings
from ml.features import build_features


@dataclass(frozen=True)
class PredictionResult:
    price_rub: float
    price_m2: float
    raw_prediction: float
    features: dict[str, Any]


class PricePredictor:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.artifacts = self._load_artifacts(settings.artifacts_path)
        self.feature_names: list[str] = list(self.artifacts["features"])
        self.target_mode = self.artifacts.get("target_mode", "log_price_rub")
        self.model = self._load_model(settings.model_path)

    @staticmethod
    def _load_artifacts(path):
        with open(path, "rb") as file:
            return pickle.load(file)

    @staticmethod
    def _load_model(path):
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise RuntimeError("Package catboost is not installed. Run: pip install -r requirements.txt") from exc

        model = CatBoostRegressor()
        model.load_model(str(path))
        return model

    async def predict(self, user_input: dict[str, Any]) -> PredictionResult:
        features = await build_features(user_input, self.artifacts, self.settings)
        row = {name: features.get(name) for name in self.feature_names}
        frame = pd.DataFrame([row], columns=self.feature_names)
        raw_prediction = float(self.model.predict(frame)[0])
        price_rub = self._inverse_target(raw_prediction)
        area_m2 = float(user_input["area_m2"])
        price_m2 = price_rub / area_m2 if area_m2 else 0.0
        return PredictionResult(
            price_rub=price_rub,
            price_m2=price_m2,
            raw_prediction=raw_prediction,
            features=row,
        )

    def _inverse_target(self, raw_prediction: float) -> float:
        if self.target_mode in {"log_price_rub", "log1p_price_rub", "log1p(price_rub)"}:
            return max(0.0, math.expm1(raw_prediction))
        return max(0.0, raw_prediction)
