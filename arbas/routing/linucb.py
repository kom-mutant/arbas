from __future__ import annotations

import math
import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np


class _Reservation(NamedTuple):
    model: str
    expires_at: float
    features: np.ndarray


def _check_features(features: np.ndarray, dim: int) -> np.ndarray:
    x = np.asarray(features, dtype=float)
    if x.shape != (dim,):
        raise ValueError(f"feature shape {x.shape} != selector dim ({dim},)")
    return x


class LinUCB:
    """Disjoint LinUCB (Li et al. 2010): one ridge-regression arm per model."""

    name = "linucb"

    def __init__(
        self,
        models: Sequence[str],
        *,
        feature_names: Sequence[str],
        alpha_ucb: float,
        lam: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.models = list(models)
        if not self.models:
            raise ValueError("models must be non-empty")
        self.index = {model: i for i, model in enumerate(self.models)}
        self.feature_names = tuple(feature_names)
        self.d = len(self.feature_names)
        self.alpha_ucb = float(alpha_ucb)
        self.rng = np.random.default_rng(seed)
        k = len(self.models)
        self.A = np.stack([lam * np.eye(self.d) for _ in range(k)])
        self.b = np.zeros((k, self.d))
        self._Ainv = np.stack([np.eye(self.d) / lam for _ in range(k)])
        self.pulls = np.zeros(k, dtype=int)
        self.n_select = 0
        self.n_update = 0
        self.updates = np.zeros(k, dtype=int)
        self.reservations: dict[str, _Reservation] = {}
        self.reward_parameters: tuple[str, float, float, int | None] | None = None

    def scores(self, features: np.ndarray, *, explore: bool = True) -> dict[str, float]:
        x = _check_features(features, self.d)
        out: dict[str, float] = {}
        for j, model in enumerate(self.models):
            theta = self._Ainv[j] @ self.b[j]
            score = float(theta @ x)
            if explore:
                score += self._exploration_bonus(j, x)
            out[model] = score
        return out

    def _exploration_bonus(self, arm: int, x: np.ndarray) -> float:
        # Pending observations reduce uncertainty without contributing a reward to the mean.
        pending = [item.features for item in self.reservations.values() if item.model == self.models[arm]]
        if pending:
            design = np.stack(pending)
            direction = np.linalg.solve(self.A[arm] + design.T @ design, x)
        else:
            direction = self._Ainv[arm] @ x
        return self.alpha_ucb * math.sqrt(max(float(x @ direction), 0.0))

    def select(self, features: np.ndarray) -> str:
        model = self.choose(features, self.rng)
        self.record_selection(model)
        return model

    def choose(self, features: np.ndarray, rng: np.random.Generator, *, explore: bool = True, warmup: int = 0) -> str:
        if explore and warmup:
            coverage = self.updates.copy()
            for item in self.reservations.values():
                coverage[self.index[item.model]] += 1
            if coverage.min() < warmup:
                return self.models[int(rng.choice(np.flatnonzero(coverage == coverage.min())))]
        vals = np.array(list(self.scores(features, explore=explore).values()))
        best = np.flatnonzero(vals >= vals.max() - 1e-12)
        return self.models[int(rng.choice(best))]

    def record_selection(self, model: str) -> None:
        self.n_select += 1
        self.pulls[self.index[model]] += 1

    def update(self, features: np.ndarray, model: str, reward: float) -> None:
        j = self.index[model]
        x = _check_features(features, self.d)
        self.n_update += 1
        self.updates[j] += 1
        self.A[j] += np.outer(x, x)
        self.b[j] += reward * x
        self._Ainv[j] = np.linalg.inv(self.A[j])

    def state(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "models": self.models,
            "n_select": self.n_select,
            "n_update": self.n_update,
            "alpha_ucb": self.alpha_ucb,
            "dim": self.d,
            "feature_names": list(self.feature_names),
            "theta": {model: (self._Ainv[j] @ self.b[j]).tolist() for j, model in enumerate(self.models)},
            "pulls": {model: int(self.pulls[j]) for j, model in enumerate(self.models)},
        }

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> LinUCB:
        with open(path, "rb") as f:
            return _CheckpointReader(f).load()


class _CheckpointReader(pickle.Unpickler):
    """Read trusted checkpoints written before the ARBAS package migration."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "examples.swe_smith.hierarchical.oracle" and name in {"LinUCB", "_Reservation"}:
            module = __name__
        return super().find_class(module, name)
