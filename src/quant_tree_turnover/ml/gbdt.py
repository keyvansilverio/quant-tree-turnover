"""Exact binary log-loss Newton-Raphson Gradient Boosted Decision Trees."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from quant_tree_turnover.models.schemas import FEATURE_NAMES


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic sigmoid."""
    arr = np.asarray(x, dtype=np.float64)
    clipped = np.clip(arr, -30.0, 30.0)
    out = np.where(
        clipped >= 0.0,
        1.0 / (1.0 + np.exp(-clipped)),
        np.exp(clipped) / (1.0 + np.exp(clipped)),
    )
    return float(out) if np.ndim(x) == 0 else out


@dataclass
class _SerializedTree:
    """JSON-serializable CART regression tree with Newton-Raphson leaf values."""

    children_left: np.ndarray
    children_right: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    value: np.ndarray

    @classmethod
    def from_sklearn_tree(
        cls,
        tree: DecisionTreeRegressor,
        leaf_gammas: dict[int, float],
    ) -> _SerializedTree:
        """Extract tree topology and populate Newton leaf steps + internal node means."""
        inner = tree.tree_
        children_left = inner.children_left.astype(np.int64).copy()
        children_right = inner.children_right.astype(np.int64).copy()
        feature = inner.feature.astype(np.int64).copy()
        threshold = inner.threshold.astype(np.float64).copy()
        n_samples = inner.n_node_samples.astype(np.float64)
        n_nodes = len(children_left)
        value = np.zeros(n_nodes, dtype=np.float64)

        # Populate bottom-up so internal nodes hold sample-weighted mean of child leaf values.
        for node in range(n_nodes - 1, -1, -1):
            left = int(children_left[node])
            right = int(children_right[node])
            if left == -1:
                value[node] = float(leaf_gammas.get(node, 0.0))
            else:
                n_l = float(n_samples[left])
                n_r = float(n_samples[right])
                denom = max(n_l + n_r, 1.0)
                value[node] = (n_l * value[left] + n_r * value[right]) / denom

        return cls(
            children_left=children_left,
            children_right=children_right,
            feature=feature,
            threshold=threshold,
            value=value,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Vectorized traversal matching sklearn's float32 threshold routing."""
        X_f32 = np.asarray(X, dtype=np.float32)
        n_rows = X_f32.shape[0]
        nodes = np.zeros(n_rows, dtype=np.int64)
        row_idx = np.arange(n_rows)
        n_nodes = len(self.children_left)

        for _ in range(n_nodes):
            is_internal = self.children_left[nodes] != -1
            if not np.any(is_internal):
                break
            safe_feats = np.where(is_internal, self.feature[nodes], 0)
            go_left = X_f32[row_idx, safe_feats] <= self.threshold[nodes]
            next_nodes = np.where(go_left, self.children_left[nodes], self.children_right[nodes])
            nodes = np.where(is_internal, next_nodes, nodes)

        return self.value[nodes]

    def path_contributions(
        self,
        x_f32: np.ndarray,
        eta: float,
        contribs: np.ndarray,
    ) -> float:
        """Accumulate exact tree-path feature attributions and return leaf prediction."""
        node = 0
        while int(self.children_left[node]) != -1:
            feat_idx = int(self.feature[node])
            go_left = float(x_f32[feat_idx]) <= float(self.threshold[node])
            next_node = int(self.children_left[node] if go_left else self.children_right[node])
            contribs[feat_idx] += eta * float(self.value[next_node] - self.value[node])
            node = next_node
        return float(self.value[node])

    def to_dict(self) -> dict[str, list[int] | list[float]]:
        """Convert arrays to pure JSON-compatible Python lists."""
        return {
            "children_left": [int(v) for v in self.children_left],
            "children_right": [int(v) for v in self.children_right],
            "feature": [int(v) for v in self.feature],
            "threshold": [float(v) for v in self.threshold],
            "value": [float(v) for v in self.value],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _SerializedTree:
        """Reconstruct a tree from a JSON dict."""
        return cls(
            children_left=np.asarray(data["children_left"], dtype=np.int64),
            children_right=np.asarray(data["children_right"], dtype=np.int64),
            feature=np.asarray(data["feature"], dtype=np.int64),
            threshold=np.asarray(data["threshold"], dtype=np.float64),
            value=np.asarray(data["value"], dtype=np.float64),
        )


class GradientTreeEnsemble:
    """Binary log-loss Gradient Boosted Decision Tree with Newton-Raphson leaf steps."""

    def __init__(
        self,
        n_estimators: int = 60,
        learning_rate: float = 0.08,
        max_depth: int = 3,
        min_samples_leaf: int = 25,
        l2_reg: float = 2.0,
        subsample: float = 0.85,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_reg = float(l2_reg)
        self.subsample = float(subsample)
        self.random_state = int(random_state)

        self.f0: float = 0.0
        self.n_features: int = 0
        self.trees: list[_SerializedTree] = []
        self._feature_importances_raw: np.ndarray = np.zeros(0, dtype=np.float64)
        self._fitted: bool = False

    @property
    def eta(self) -> float:
        """Alias for learning_rate matching F(x) = F0 + eta * sum(f_m(x))."""
        return self.learning_rate

    def fit(self, X: np.ndarray, y: np.ndarray) -> GradientTreeEnsemble:
        """Fit Newton-Raphson binary log-loss GBDT ensemble on (X, y)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()

        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D X array, got shape {X_arr.shape}")
        if X_arr.shape[0] == 0 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"Mismatched or empty X/y shapes: {X_arr.shape[0]} vs {y_arr.shape[0]}"
            )

        n_samples, n_features = X_arr.shape
        self.n_features = n_features
        p_bar = float(np.clip(np.mean(y_arr), 1e-6, 1.0 - 1e-6))
        self.f0 = float(np.log(p_bar / (1.0 - p_bar)))

        scores = np.full(n_samples, self.f0, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)

        self.trees = []
        self._feature_importances_raw = np.zeros(n_features, dtype=np.float64)

        for _ in range(self.n_estimators):
            probs = np.asarray(sigmoid(scores), dtype=np.float64)
            residuals = y_arr - probs
            hessians = np.maximum(probs * (1.0 - probs), 1e-12)

            if self.subsample < 1.0 and n_samples > 1:
                sub_size = max(1, int(np.floor(self.subsample * n_samples)))
                idx = rng.choice(n_samples, size=sub_size, replace=False)
            else:
                idx = np.arange(n_samples)

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            tree.fit(X_arr[idx], residuals[idx])

            leaf_ids_sub = tree.apply(X_arr[idx])
            leaf_gammas: dict[int, float] = {}
            res_sub = residuals[idx]
            hess_sub = hessians[idx]
            for leaf_id in np.unique(leaf_ids_sub):
                mask = leaf_ids_sub == leaf_id
                grad_sum = float(np.sum(res_sub[mask]))
                hess_sum = float(np.sum(hess_sub[mask]))
                leaf_gammas[int(leaf_id)] = grad_sum / (hess_sum + self.l2_reg)

            serialized = _SerializedTree.from_sklearn_tree(tree, leaf_gammas)
            self.trees.append(serialized)
            self._feature_importances_raw += tree.feature_importances_

            scores += self.learning_rate * serialized.predict(X_arr)

        self._fitted = True
        return self

    def _validate_predict_input(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("GradientTreeEnsemble must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features:
            raise ValueError(
                f"Expected shape (n, {self.n_features}), got {X_arr.shape}"
            )
        return X_arr

    def predict_components(
        self,
        X: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (f0_arr, tree_sum, raw_log_odds) where raw_log_odds = f0 + eta * tree_sum."""
        X_arr = self._validate_predict_input(X)
        n_rows = X_arr.shape[0]
        f0_arr = np.full(n_rows, self.f0, dtype=np.float64)
        tree_sum = np.zeros(n_rows, dtype=np.float64)

        for tree in self.trees:
            tree_sum += tree.predict(X_arr)

        raw_log_odds = f0_arr + self.learning_rate * tree_sum
        return f0_arr, tree_sum, raw_log_odds

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return binary probability matrix [[p_Down_raw, p_Up_raw], ...]."""
        _, _, raw_log_odds = self.predict_components(X)
        p_up = np.asarray(sigmoid(raw_log_odds), dtype=np.float64)
        p_down = 1.0 - p_up
        return np.column_stack([p_down, p_up])

    def explain_single(
        self,
        x: np.ndarray,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Return exact GBDT log-odds trace and top contributing features for one sample."""
        X_arr = self._validate_predict_input(x)
        if X_arr.shape[0] != 1:
            raise ValueError(f"explain_single expects 1 sample, got {X_arr.shape[0]}")
        if len(feature_names) != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} feature names, got {len(feature_names)}"
            )

        x_f32 = X_arr[0].astype(np.float32)
        contribs = np.zeros(self.n_features, dtype=np.float64)
        tree_sum = 0.0
        for tree in self.trees:
            tree_sum += tree.path_contributions(x_f32, self.learning_rate, contribs)

        raw_log_odds = float(self.f0 + self.learning_rate * tree_sum)
        raw_p_up = float(sigmoid(raw_log_odds))

        order = np.argsort(-np.abs(contribs))[:top_k]
        top_features = {
            feature_names[int(idx)]: float(contribs[int(idx)])
            for idx in order
        }

        return {
            "f0": float(self.f0),
            "eta": float(self.learning_rate),
            "tree_sum": float(tree_sum),
            "raw_log_odds": raw_log_odds,
            "raw_p_up": raw_p_up,
            "top_features": top_features,
        }

    def feature_importances(
        self,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
    ) -> dict[str, float]:
        """Return normalized feature importances keyed by feature name."""
        if not self._fitted:
            return {name: 0.0 for name in feature_names}
        if len(feature_names) != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} feature names, got {len(feature_names)}"
            )
        total = float(np.sum(self._feature_importances_raw))
        if total <= 0.0:
            return {name: 0.0 for name in feature_names}
        normalized = self._feature_importances_raw / total
        return {
            name: float(normalized[i])
            for i, name in enumerate(feature_names)
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize ensemble parameters and trees to a pure JSON-safe dict."""
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "l2_reg": self.l2_reg,
            "subsample": self.subsample,
            "random_state": self.random_state,
            "f0": self.f0,
            "n_features": self.n_features,
            "feature_importances_raw": [float(v) for v in self._feature_importances_raw],
            "trees": [tree.to_dict() for tree in self.trees],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GradientTreeEnsemble:
        """Deserialize ensemble from a JSON dict."""
        obj = cls(
            n_estimators=int(data["n_estimators"]),
            learning_rate=float(data["learning_rate"]),
            max_depth=int(data["max_depth"]),
            min_samples_leaf=int(data["min_samples_leaf"]),
            l2_reg=float(data["l2_reg"]),
            subsample=float(data["subsample"]),
            random_state=int(data["random_state"]),
        )
        obj.f0 = float(data["f0"])
        obj.n_features = int(data["n_features"])
        obj._feature_importances_raw = np.asarray(
            data.get("feature_importances_raw", [0.0] * obj.n_features),
            dtype=np.float64,
        )
        obj.trees = [_SerializedTree.from_dict(t) for t in data["trees"]]
        obj._fitted = True
        return obj
