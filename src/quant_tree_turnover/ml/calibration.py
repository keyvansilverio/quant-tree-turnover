"""Probability calibration (Platt + temperature, Isotonic) and calibration metrics."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from quant_tree_turnover.ml.gbdt import sigmoid

_PROB_EPS = 1e-5
_LOGISTIC_REG_KWARGS: dict[str, Any] = (
    {"alpha": 0.01}
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters
    else {"C": 100.0}
)


class PlattCalibrator:
    """Logistic regression calibrator on raw log-odds with inference temperature scaling."""

    def __init__(self, temperature: float = 1.0) -> None:
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)
        self.a: float = 1.0
        self.b: float = 0.0
        self._fitted: bool = False

    def fit(self, raw_log_odds: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        """Fit logistic slope `a` and intercept `b` on raw log-odds `z`."""
        z = np.asarray(raw_log_odds, dtype=np.float64).ravel()
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        if z.shape[0] == 0 or z.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Mismatched or empty inputs: {z.shape[0]} vs {y_arr.shape[0]}")

        unique_classes = np.unique(y_arr)
        if unique_classes.size < 2:
            p_bar = float(np.clip(np.mean(y_arr), _PROB_EPS, 1.0 - _PROB_EPS))
            self.a = 1.0
            self.b = float(np.log(p_bar / (1.0 - p_bar)) - np.mean(z))
            self._fitted = True
            return self

        lr = LogisticRegression(solver="lbfgs", max_iter=1000, **_LOGISTIC_REG_KWARGS)
        lr.fit(z.reshape(-1, 1), y_arr)
        self.a = float(lr.coef_[0, 0])
        self.b = float(lr.intercept_[0])
        self._fitted = True
        return self

    def predict_log_odds(
        self,
        raw_log_odds: np.ndarray,
        temperature: float | None = None,
    ) -> np.ndarray:
        """Return temperature-scaled calibrated log-odds `(a * z + b) / temperature`."""
        temp = self.temperature if temperature is None else float(temperature)
        if temp <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temp}")
        z = np.asarray(raw_log_odds, dtype=np.float64)
        return (self.a * z + self.b) / temp

    def predict(
        self,
        raw_log_odds: np.ndarray,
        temperature: float | None = None,
    ) -> np.ndarray:
        """Return calibrated P(UP) in [1e-5, 1 - 1e-5]."""
        cal_z = self.predict_log_odds(raw_log_odds, temperature=temperature)
        p_up = np.asarray(sigmoid(cal_z), dtype=np.float64)
        return np.clip(p_up, _PROB_EPS, 1.0 - _PROB_EPS)

    def predict_proba(
        self,
        raw_log_odds: np.ndarray,
        temperature: float | None = None,
    ) -> np.ndarray:
        """Return [[p_down, p_up], ...] with p_up + p_down == 1.0."""
        p_up = self.predict(raw_log_odds, temperature=temperature)
        p_down = 1.0 - p_up
        return np.column_stack([p_down, p_up])

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters to JSON-safe dict."""
        return {
            "method": "platt",
            "temperature": self.temperature,
            "a": self.a,
            "b": self.b,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlattCalibrator:
        """Deserialize PlattCalibrator from JSON dict."""
        obj = cls(temperature=float(data.get("temperature", 1.0)))
        obj.a = float(data["a"])
        obj.b = float(data["b"])
        obj._fitted = True
        return obj


class IsotonicCalibrator:
    """Monotonic isotonic regression calibrator mapping raw p_up -> calibrated p_up."""

    def __init__(self, temperature: float = 1.0) -> None:
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)
        self.x_thresholds: np.ndarray = np.array([0.0, 1.0], dtype=np.float64)
        self.y_thresholds: np.ndarray = np.array([_PROB_EPS, 1.0 - _PROB_EPS], dtype=np.float64)
        self._fitted: bool = False

    def fit(self, raw_p_up: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        """Fit monotonic mapping from raw P(UP) to calibrated P(UP)."""
        p = np.asarray(raw_p_up, dtype=np.float64).ravel()
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if p.shape[0] == 0 or p.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Mismatched or empty inputs: {p.shape[0]} vs {y_arr.shape[0]}")

        iso = IsotonicRegression(y_min=_PROB_EPS, y_max=1.0 - _PROB_EPS, out_of_bounds="clip")
        iso.fit(np.clip(p, 0.0, 1.0), y_arr)
        self.x_thresholds = np.asarray(iso.X_thresholds_, dtype=np.float64).copy()
        self.y_thresholds = np.asarray(iso.y_thresholds_, dtype=np.float64).copy()
        self._fitted = True
        return self

    def predict(
        self,
        raw_p_up: np.ndarray,
        temperature: float | None = None,
    ) -> np.ndarray:
        """Return calibrated P(UP) clipped to [1e-5, 1 - 1e-5]."""
        temp = self.temperature if temperature is None else float(temperature)
        if temp <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temp}")
        p = np.asarray(raw_p_up, dtype=np.float64)
        p_iso = np.interp(np.clip(p, 0.0, 1.0), self.x_thresholds, self.y_thresholds)
        p_iso = np.clip(p_iso, _PROB_EPS, 1.0 - _PROB_EPS)
        if abs(temp - 1.0) > 1e-9:
            logits = np.log(p_iso / (1.0 - p_iso))
            p_iso = np.asarray(sigmoid(logits / temp), dtype=np.float64)
            p_iso = np.clip(p_iso, _PROB_EPS, 1.0 - _PROB_EPS)
        return p_iso

    def predict_proba(
        self,
        raw_p_up: np.ndarray,
        temperature: float | None = None,
    ) -> np.ndarray:
        """Return [[p_down, p_up], ...] with p_up + p_down == 1.0."""
        p_up = self.predict(raw_p_up, temperature=temperature)
        p_down = 1.0 - p_up
        return np.column_stack([p_down, p_up])

    def to_dict(self) -> dict[str, Any]:
        """Serialize piecewise-linear isotonic curve to JSON-safe dict."""
        return {
            "method": "isotonic",
            "temperature": self.temperature,
            "x_thresholds": [float(v) for v in self.x_thresholds],
            "y_thresholds": [float(v) for v in self.y_thresholds],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IsotonicCalibrator:
        """Deserialize IsotonicCalibrator from JSON dict."""
        obj = cls(temperature=float(data.get("temperature", 1.0)))
        obj.x_thresholds = np.asarray(data["x_thresholds"], dtype=np.float64)
        obj.y_thresholds = np.asarray(data["y_thresholds"], dtype=np.float64)
        obj._fitted = True
        return obj


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Brier score, log-loss, Expected Calibration Error, and reliability bins."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 2 and p.shape[1] == 2:
        p = p[:, 1]
    p = p.ravel()

    if y.shape[0] == 0 or y.shape[0] != p.shape[0]:
        raise ValueError(f"Mismatched or empty inputs: {y.shape[0]} vs {p.shape[0]}")

    p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
    brier_score = float(np.mean((p_clip - y) ** 2))
    log_loss = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = float(y.shape[0])
    ece = 0.0
    reliability_bins: list[dict[str, float]] = []

    for i in range(n_bins):
        low = float(edges[i])
        high = float(edges[i + 1])
        bin_center = 0.5 * (low + high)
        if i == n_bins - 1:
            mask = (p_clip >= low) & (p_clip <= high)
        else:
            mask = (p_clip >= low) & (p_clip < high)

        count = int(np.sum(mask))
        if count > 0:
            mean_pred = float(np.mean(p_clip[mask]))
            emp_freq = float(np.mean(y[mask]))
            ece += (count / n_total) * abs(emp_freq - mean_pred)
        else:
            mean_pred = bin_center
            emp_freq = 0.0

        reliability_bins.append(
            {
                "bin_center": bin_center,
                "mean_pred": mean_pred,
                "emp_freq": emp_freq,
                "count": float(count),
            }
        )

    return {
        "brier_score": brier_score,
        "log_loss": log_loss,
        "ece": float(ece),
        "reliability_bins": reliability_bins,
    }
