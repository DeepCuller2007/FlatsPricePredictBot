from __future__ import annotations

import math
import pickle
import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from config import Settings
from ml.features import build_features


class EmbeddingFeatureError(RuntimeError):
    pass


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
        features = self._add_pca_embedding_features(features, user_input)
        frame = self._build_model_frame(features)
        raw_prediction = float(self.model.predict(frame)[0])
        price_rub = self._inverse_target(raw_prediction)
        area_m2 = float(user_input["area_m2"])
        price_m2 = price_rub / area_m2 if area_m2 else 0.0
        return PredictionResult(
            price_rub=price_rub,
            price_m2=price_m2,
            raw_prediction=raw_prediction,
            features=frame.iloc[0].to_dict(),
        )

    def _add_pca_embedding_features(
        self,
        features: dict[str, Any],
        user_input: dict[str, Any],
    ) -> dict[str, Any]:
        pca = self.artifacts.get("final_pca")
        embedding_cols = list(self.artifacts.get("embedding_cols") or [])
        pca_n_components = int(self.artifacts.get("pca_n_components") or 0)
        if pca is None or not embedding_cols or pca_n_components <= 0:
            return features

        expected_input_dim = int(getattr(pca, "n_features_in_", 0) or 0)
        if expected_input_dim <= 0:
            raise EmbeddingFeatureError("final_pca has no valid n_features_in_; cannot build PCA embedding features.")
        if expected_input_dim % len(embedding_cols) != 0:
            raise EmbeddingFeatureError(
                f"final_pca expects {expected_input_dim} values, but there are {len(embedding_cols)} embedding columns."
            )

        per_embedding_dim = expected_input_dim // len(embedding_cols)
        vectors = [
            self._get_embedding_vector(column, per_embedding_dim, user_input)
            for column in embedding_cols
        ]
        merged = np.hstack(vectors).reshape(1, -1)
        if merged.shape[1] != expected_input_dim:
            raise EmbeddingFeatureError(
                f"Combined embeddings have size {merged.shape[1]}, expected {expected_input_dim}."
            )

        transformed = pca.transform(merged)
        if transformed.shape != (1, pca_n_components):
            raise EmbeddingFeatureError(
                f"final_pca returned shape {transformed.shape}, expected (1, {pca_n_components})."
            )

        result = dict(features)
        for index in range(pca_n_components):
            result[f"pca_emb_{index}"] = float(transformed[0, index])
        for column in embedding_cols:
            result.pop(column, None)
        return result

    def _get_embedding_vector(
        self,
        column: str,
        expected_dim: int,
        user_input: dict[str, Any],
    ) -> np.ndarray:
        raw_value = user_input.get(column)
        if raw_value is not None:
            try:
                vector = np.asarray(raw_value, dtype=float).reshape(-1)
            except (TypeError, ValueError) as exc:
                raise EmbeddingFeatureError(f"Embedding '{column}' must be a numeric vector.") from exc
        else:
            text = self._embedding_source_text(column, user_input)
            if not text:
                raise EmbeddingFeatureError(f"Cannot build embedding '{column}': source text is empty.")
            vector = self._hash_text_embedding(text, expected_dim)

        if vector.shape[0] != expected_dim:
            raise EmbeddingFeatureError(
                f"Embedding '{column}' has size {vector.shape[0]}, expected {expected_dim}."
            )
        return vector

    @staticmethod
    def _embedding_source_text(column: str, user_input: dict[str, Any]) -> str:
        description = str(user_input.get("description") or "").strip()
        if column == "embedding_x":
            parts = [
                user_input.get("address"),
                user_input.get("district"),
                user_input.get("metro_station"),
            ]
        elif column == "embedding_y":
            parts = [
                user_input.get("housing_type"),
                user_input.get("house_type"),
                user_input.get("parking"),
                user_input.get("lifts_info"),
                user_input.get("rooms"),
                user_input.get("area_m2"),
            ]
        else:
            parts = [description, user_input.get("address"), user_input.get("metro_station")]
        return " ".join(str(part).strip() for part in parts if part not in (None, ""))

    @staticmethod
    def _hash_text_embedding(text: str, dimension: int) -> np.ndarray:
        if dimension <= 0:
            raise EmbeddingFeatureError(f"Invalid embedding dimension: {dimension}.")

        vector = np.zeros(dimension, dtype=float)
        tokens = text.lower().split()
        if not tokens:
            raise EmbeddingFeatureError("Cannot build embedding: source text has no tokens.")

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
            index = int.from_bytes(digest[:8], "little") % dimension
            sign = 1.0 if digest[8] % 2 == 0 else -1.0
            vector[index] += sign

        norm = np.linalg.norm(vector)
        if norm == 0:
            raise EmbeddingFeatureError("Cannot build embedding: generated zero vector.")
        return vector / norm

    def _build_model_frame(self, features: dict[str, Any]) -> pd.DataFrame:
        row = {name: features.get(name) for name in self.feature_names}
        for column in self.artifacts.get("cat_features", []):
            if column in row and row[column] in (None, ""):
                row[column] = "missing"
        return pd.DataFrame([row], columns=self.feature_names)

    def _inverse_target(self, raw_prediction: float) -> float:
        if self.target_mode in {"log_price_rub", "log1p_price_rub", "log1p(price_rub)"}:
            return max(0.0, math.expm1(raw_prediction))
        return max(0.0, raw_prediction)
