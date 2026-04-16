"""
Wrappers de modelos ML para estimação de probabilidades.

Encapsula treinamento, predição e calibração de modelos usados
pela ValueBetStrategy e outros componentes.

Modelos disponíveis:
- LogisticModel: rápido, bom baseline
- GBMModel: gradient boosting, melhor acurácia
- EnsembleModel: combina múltiplos modelos
"""

from __future__ import annotations

import logging
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


class ProbabilityModel(ABC):
    """Interface para modelos de probabilidade."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Treina o modelo."""
        ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Retorna P(YES) para cada amostra. Shape: (n_samples,)."""
        ...

    @property
    @abstractmethod
    def is_fitted(self) -> bool:
        ...

    def save(self, path: str | Path) -> None:
        """Serializa modelo para disco."""
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Modelo salvo em %s", path)

    @staticmethod
    def load(path: str | Path) -> ProbabilityModel:
        """Carrega modelo do disco."""
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info("Modelo carregado de %s", path)
        return model


class LogisticModel(ProbabilityModel):
    """
    Regressão logística calibrada.
    Rápido de treinar, bom baseline para mercados de predição.
    """

    def __init__(self, C: float = 1.0) -> None:
        self.C = C
        self._model: Any = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.linear_model import LogisticRegression

        base = LogisticRegression(C=self.C, max_iter=1000, random_state=42)
        self._model = CalibratedClassifierCV(base, cv=3, method="isotonic")
        self._model.fit(X, y)
        logger.info("LogisticModel treinado: %d amostras, %d features", *X.shape)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Modelo não treinado")
        return self._model.predict_proba(X)[:, 1]

    @property
    def is_fitted(self) -> bool:
        return self._model is not None


class GBMModel(ProbabilityModel):
    """
    Gradient Boosting calibrado.
    Melhor acurácia que logístico, mais lento para treinar.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.1,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self._model: Any = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.ensemble import GradientBoostingClassifier

        base = GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=42,
        )
        self._model = CalibratedClassifierCV(base, cv=3, method="isotonic")
        self._model.fit(X, y)
        logger.info("GBMModel treinado: %d amostras, %d features", *X.shape)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Modelo não treinado")
        return self._model.predict_proba(X)[:, 1]

    @property
    def is_fitted(self) -> bool:
        return self._model is not None


class EnsembleModel(ProbabilityModel):
    """
    Ensemble que combina múltiplos modelos por média ponderada.
    """

    def __init__(
        self,
        models: Optional[list[ProbabilityModel]] = None,
        weights: Optional[list[float]] = None,
    ) -> None:
        self.models = models or [LogisticModel(), GBMModel()]
        self.weights = weights or [1.0 / len(self.models)] * len(self.models)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        for m in self.models:
            m.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = np.zeros(X.shape[0])
        for model, w in zip(self.models, self.weights):
            preds += w * model.predict_proba(X)
        return preds

    @property
    def is_fitted(self) -> bool:
        return all(m.is_fitted for m in self.models)
