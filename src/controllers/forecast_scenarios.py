from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class ScenarioConfig:
    n: int
    pv_sigma: float
    load_sigma: float
    pv_bias: float = 0.0
    load_bias: float = 0.0
    seed: int = 42


def scenario_forecasts(
    pv_hat: np.ndarray,
    load_hat: np.ndarray,
    cfg: ScenarioConfig,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(cfg.seed))

    pv_hat = np.asarray(pv_hat, dtype=float)
    load_hat = np.asarray(load_hat, dtype=float)

    pv_err = cfg.pv_bias + cfg.pv_sigma * rng.standard_normal(size=(cfg.n, len(pv_hat)))
    ld_err = cfg.load_bias + cfg.load_sigma * rng.standard_normal(size=(cfg.n, len(load_hat)))

    pv_s = np.clip(pv_hat[None, :] * (1.0 + pv_err), 0.0, None)
    ld_s = np.clip(load_hat[None, :] * (1.0 + ld_err), 0.0, None)

    return pv_s, ld_s


def deficit_quantile(
    pv_s: np.ndarray,
    load_s: np.ndarray,
    q: float,
) -> np.ndarray:
    pv_s = np.asarray(pv_s, dtype=float)
    load_s = np.asarray(load_s, dtype=float)

    deficit = np.clip(load_s - pv_s, 0.0, None)

    qv = float(q)
    if not np.isfinite(qv):
        qv = 0.9
    qv = min(1.0, max(0.0, qv))

    return np.quantile(deficit, q=qv, axis=0)