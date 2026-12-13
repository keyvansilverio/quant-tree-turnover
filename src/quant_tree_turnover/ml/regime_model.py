"""Regime-aware GBDT + calibrated probability ensemble with safe JSON persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from quant_tree_turnover.config import ModelConfig, RegimeParamConfig
from quant_tree_turnover.ml.calibration import IsotonicCalibrator, PlattCalibrator
from quant_tree_turnover.ml.gbdt import GradientTreeEnsemble, sigmoid
from quant_tree_turnover.models.schemas import (
    FEATURE_NAMES,
    FeatureVector,
    ModelPrediction,
    VolatilityRegime,
)

Calibrator = PlattCalibrator | IsotonicCalibrator
_PROB_EPS = 1e-5


def _calibrator_from_dict(data: dict[str, Any]) -> Calibrator:
    method = str(data.get("method", "platt")).lower()
    if method == "isotonic":
        return IsotonicCalibrator.from_dict(data)
    if method == "platt":
        return PlattCalibrator.from_dict(data)
    raise ValueError(f"Unsupported calibration method in artifact: {method}")


class RegimeAwareEnsemble:
    """Combines a global GBDT + calibrator with regime-specific models and temperature."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        regime_cfg: RegimeParamConfig,
        global_ensemble: GradientTreeEnsemble,
        global_calibrator: Calibrator,
        regime_ensembles: dict[VolatilityRegime, GradientTreeEnsemble] | None = None,
        regime_calibrators: dict[VolatilityRegime, Calibrator] | None = None,
    ) -> None:
        self.model_cfg = model_cfg
        self.regime_cfg = regime_cfg
        self.global_ensemble = global_ensemble
        self.global_calibrator = global_calibrator
        self.regime_ensembles: dict[VolatilityRegime, GradientTreeEnsemble] = dict(
            regime_ensembles or {}
        )
        self.regime_calibrators: dict[VolatilityRegime, Calibrator] = dict(
            regime_calibrators or {}
        )

    def _temperature_for_regime(self, regime: VolatilityRegime) -> float:
        if regime == VolatilityRegime.LOW_VOL:
            return float(self.regime_cfg.low_vol_temperature)
        if regime == VolatilityRegime.HIGH_VOL:
            return float(self.regime_cfg.high_vol_temperature)
        return float(self.regime_cfg.normal_vol_temperature)

    def _calibrate(
        self,
        raw_log_odds: float,
        raw_p_up: float,
        regime: VolatilityRegime,
    ) -> float:
        temp = self._temperature_for_regime(regime)
        reg_cal = self.regime_calibrators.get(regime)
        w = float(self.model_cfg.regime_blend_weight)

        if isinstance(self.global_calibrator, PlattCalibrator):
            z_g = float(
                self.global_calibrator.predict_log_odds(
                    np.array([raw_log_odds], dtype=np.float64),
                    temperature=1.0,
                )[0]
            )
            if isinstance(reg_cal, PlattCalibrator):
                z_r = float(
                    reg_cal.predict_log_odds(
                        np.array([raw_log_odds], dtype=np.float64),
                        temperature=1.0,
                    )[0]
                )
                z_cal = (1.0 - w) * z_g + w * z_r
            else:
                z_cal = z_g
            p_up = float(sigmoid(z_cal / temp))
            return float(np.clip(p_up, _PROB_EPS, 1.0 - _PROB_EPS))

        p_g = float(
            self.global_calibrator.predict(
                np.array([raw_p_up], dtype=np.float64),
                temperature=1.0,
            )[0]
        )
        if isinstance(reg_cal, IsotonicCalibrator):
            p_r = float(
                reg_cal.predict(
                    np.array([raw_p_up], dtype=np.float64),
                    temperature=1.0,
                )[0]
            )
            p_iso = float(np.clip((1.0 - w) * p_g + w * p_r, _PROB_EPS, 1.0 - _PROB_EPS))
        else:
            p_iso = p_g

        z_iso = float(np.log(p_iso / (1.0 - p_iso)))
        p_up = float(sigmoid(z_iso / temp))
        return float(np.clip(p_up, _PROB_EPS, 1.0 - _PROB_EPS))

    def predict(self, fv: FeatureVector) -> ModelPrediction:
        """Predict calibrated binary Up/Down probabilities with full GBDT log-odds trace."""
        x = np.asarray(fv.to_ordered_list(), dtype=np.float64).reshape(1, -1)
        f0_g_arr, tree_sum_g_arr, z_g_arr = self.global_ensemble.predict_components(x)
        f0_g = float(f0_g_arr[0])
        tree_sum_g = float(tree_sum_g_arr[0])
        z_g = float(z_g_arr[0])
        eta = float(self.global_ensemble.learning_rate)

        reg_ens = self.regime_ensembles.get(fv.regime)
        w = float(self.model_cfg.regime_blend_weight)
        if reg_ens is not None:
            f0_r_arr, _, z_r_arr = reg_ens.predict_components(x)
            f0_r = float(f0_r_arr[0])
            z_r = float(z_r_arr[0])
            f0 = (1.0 - w) * f0_g + w * f0_r
            raw_log_odds = (1.0 - w) * z_g + w * z_r
            tree_sum = (raw_log_odds - f0) / eta if eta > 0.0 else tree_sum_g
        else:
            f0 = f0_g
            tree_sum = tree_sum_g
            raw_log_odds = z_g

        raw_p_up = float(sigmoid(raw_log_odds))
        p_up = self._calibrate(raw_log_odds, raw_p_up, fv.regime)
        p_down = 1.0 - p_up

        exp_g = self.global_ensemble.explain_single(
            x,
            feature_names=FEATURE_NAMES,
            top_k=len(FEATURE_NAMES),
        )["top_features"]
        if reg_ens is not None:
            exp_r = reg_ens.explain_single(
                x,
                feature_names=FEATURE_NAMES,
                top_k=len(FEATURE_NAMES),
            )["top_features"]
            blended_exp = {
                name: (1.0 - w) * float(exp_g.get(name, 0.0)) + w * float(exp_r.get(name, 0.0))
                for name in FEATURE_NAMES
            }
        else:
            blended_exp = exp_g

        top_items = sorted(blended_exp.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
        top_features = {name: float(val) for name, val in top_items}

        return ModelPrediction(
            market_id=fv.market_id,
            timestamp=fv.timestamp,
            regime=fv.regime,
            f0=float(f0),
            eta=eta,
            tree_sum=float(tree_sum),
            raw_log_odds=float(raw_log_odds),
            raw_p_up=raw_p_up,
            p_up=p_up,
            p_down=p_down,
            calibration_method=self.model_cfg.calibration_method,
            top_features=top_features,
        )

    def predict_batch(self, fvs: list[FeatureVector]) -> list[ModelPrediction]:
        """Predict calibrated outputs for a list of FeatureVectors."""
        return [self.predict(fv) for fv in fvs]

    def feature_importances(
        self,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
    ) -> dict[str, float]:
        """Return normalized feature importances from the global GBDT ensemble."""
        return self.global_ensemble.feature_importances(feature_names)

    def save(self, path: str | Path) -> Path:
        """Persist ensemble, calibrators, and configs safely as JSON (no pickle)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "model_cfg": self.model_cfg.model_dump(mode="json"),
            "regime_cfg": self.regime_cfg.model_dump(mode="json"),
            "global_ensemble": self.global_ensemble.to_dict(),
            "global_calibrator": self.global_calibrator.to_dict(),
            "regime_ensembles": {
                regime.value: ens.to_dict()
                for regime, ens in self.regime_ensembles.items()
            },
            "regime_calibrators": {
                regime.value: cal.to_dict()
                for regime, cal in self.regime_calibrators.items()
            },
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> RegimeAwareEnsemble:
        """Load a RegimeAwareEnsemble from a JSON artifact."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        model_cfg = ModelConfig.model_validate(raw["model_cfg"])
        regime_cfg = RegimeParamConfig.model_validate(raw["regime_cfg"])
        global_ensemble = GradientTreeEnsemble.from_dict(raw["global_ensemble"])
        global_calibrator = _calibrator_from_dict(raw["global_calibrator"])

        regime_ensembles = {
            VolatilityRegime(key): GradientTreeEnsemble.from_dict(val)
            for key, val in raw.get("regime_ensembles", {}).items()
        }
        regime_calibrators = {
            VolatilityRegime(key): _calibrator_from_dict(val)
            for key, val in raw.get("regime_calibrators", {}).items()
        }
        return cls(
            model_cfg=model_cfg,
            regime_cfg=regime_cfg,
            global_ensemble=global_ensemble,
            global_calibrator=global_calibrator,
            regime_ensembles=regime_ensembles,
            regime_calibrators=regime_calibrators,
        )
