"""Gaussian distribution concentration and lexical evidence."""

import numpy as np
from scipy.special import erf, ndtr

from .config import CONFIDENCE_K


def concentration(sigma: np.ndarray, tokens: np.ndarray, window: float) -> np.ndarray:
    """Return central Gaussian mass, including the observed point-mass limit."""
    if not np.isfinite(window) or window <= 0:
        raise ValueError("The Gaussian half-width must be finite and positive.")
    z = np.divide(window, sigma * np.sqrt(2), out=np.full(sigma.shape, np.inf), where=sigma > 0)
    return np.where((tokens > 0) & np.isfinite(sigma) & (sigma >= 0), erf(z), np.nan)


def gaussian_confidence(probability: np.ndarray, coverage: np.ndarray, effective_n: np.ndarray) -> np.ndarray:
    """Temper concentration with coverage and a Kish effective-count factor."""
    n = np.where(np.isfinite(effective_n), np.maximum(effective_n, 0), 0)
    c = np.where(np.isfinite(coverage), np.clip(coverage, 0, 1), 0)
    return np.where(np.isfinite(probability), probability, 0) * c * n / (n + CONFIDENCE_K)


def unit_interval_mass_outside(mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Quantify impossible Gaussian mass on the score scale."""
    positive = np.where(sigma > 0, sigma, np.nan)
    return np.where(sigma == 0, 0, ndtr(-mean / positive) + ndtr((mean - 1) / positive))
