"""Modele degradacji opon (liniowe i nieliniowe) oraz ich dopasowanie do danych.

Każdy model opisuje *przyrost* czasu okrążenia d(a) względem nowej opony,
gdzie a = liczba okrążeń przejechanych wcześniej na danym komplecie (a = 0
dla pierwszego okrążenia stintu), więc d(0) = 0.

Dopasowanie do danych z wielu stintów wykorzystuje model z efektami stałymi
stintu:   y_ij = alpha_j + d(a_ij; theta) + eps_ij,
gdzie alpha_j to tempo bazowe stintu j (zależne od kierowcy, samochodu,
ewolucji toru). Dla modeli liniowych względem parametrów stosowana jest
transformacja "within" (odjęcie średnich w stintach) i MNK; parametry
nieliniowe (punkt klifu, stała wykładnicza) wyznaczane są przeszukiwaniem
siatki (variable projection).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class DegradationModel(ABC):
    kind: str = "base"

    @abstractmethod
    def delta(self, age: np.ndarray | float) -> np.ndarray:
        """Przyrost czasu okrążenia [s] dla wieku opony `age`."""

    @property
    @abstractmethod
    def n_params(self) -> int: ...

    @abstractmethod
    def to_dict(self) -> dict: ...

    def scaled(self, factor: float) -> "DegradationModel":
        return ScaledDegradation(self, factor)

    def cumulative(self, max_age: int) -> np.ndarray:
        """D[k] = sum_{a=0}^{k-1} d(a); D[0] = 0. Długość max_age + 1."""
        d = self.delta(np.arange(max_age, dtype=float))
        return np.concatenate([[0.0], np.cumsum(d)])


@dataclass
class LinearDegradation(DegradationModel):
    rate: float  # [s/okr]
    kind = "linear"

    def delta(self, age):
        return self.rate * np.asarray(age, dtype=float)

    @property
    def n_params(self):
        return 1

    def to_dict(self):
        return {"kind": self.kind, "rate": self.rate}


@dataclass
class QuadraticDegradation(DegradationModel):
    rate: float
    curvature: float
    kind = "quadratic"

    def delta(self, age):
        a = np.asarray(age, dtype=float)
        return self.rate * a + self.curvature * a ** 2

    @property
    def n_params(self):
        return 2

    def to_dict(self):
        return {"kind": self.kind, "rate": self.rate, "curvature": self.curvature}


@dataclass
class CliffDegradation(DegradationModel):
    """Liniowa degradacja + kwadratowy "klif" po przekroczeniu cliff_age."""
    rate: float
    cliff_age: float
    cliff_coef: float
    kind = "cliff"

    def delta(self, age):
        a = np.asarray(age, dtype=float)
        return self.rate * a + self.cliff_coef * np.maximum(0.0, a - self.cliff_age) ** 2

    @property
    def n_params(self):
        return 3

    def to_dict(self):
        return {"kind": self.kind, "rate": self.rate, "cliff_age": self.cliff_age,
                "cliff_coef": self.cliff_coef}


@dataclass
class ExponentialDegradation(DegradationModel):
    """d(a) = amplitude * (exp(growth * a) - 1)."""
    amplitude: float
    growth: float
    kind = "exponential"

    def delta(self, age):
        a = np.asarray(age, dtype=float)
        return self.amplitude * np.expm1(self.growth * a)

    @property
    def n_params(self):
        return 2

    def to_dict(self):
        return {"kind": self.kind, "amplitude": self.amplitude, "growth": self.growth}


@dataclass
class ScaledDegradation(DegradationModel):
    base: DegradationModel
    factor: float
    kind = "scaled"

    def delta(self, age):
        return self.factor * self.base.delta(age)

    @property
    def n_params(self):
        return self.base.n_params

    def to_dict(self):
        return {"kind": self.kind, "factor": self.factor, "base": self.base.to_dict()}


def degradation_from_dict(d: dict) -> DegradationModel:
    kind = d["kind"]
    if kind == "linear":
        return LinearDegradation(d["rate"])
    if kind == "quadratic":
        return QuadraticDegradation(d["rate"], d["curvature"])
    if kind == "cliff":
        return CliffDegradation(d["rate"], d["cliff_age"], d["cliff_coef"])
    if kind == "exponential":
        return ExponentialDegradation(d["amplitude"], d["growth"])
    if kind == "scaled":
        return ScaledDegradation(degradation_from_dict(d["base"]), d["factor"])
    raise ValueError(f"Nieznany model degradacji: {kind}")


# --------------------------------------------------------------------------
# Dopasowanie modeli
# --------------------------------------------------------------------------

@dataclass
class FitResult:
    model: DegradationModel
    rss: float
    n_obs: int
    n_groups: int
    aic: float
    bic: float
    rmse: float
    stint_intercepts: np.ndarray
    extra_coef: tuple = ()

    def summary(self) -> str:
        return (f"{self.model.kind:<12} RMSE={self.rmse:.3f}s  AIC={self.aic:.1f}  "
                f"BIC={self.bic:.1f}  params={self.model.to_dict()}")


def _within(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Odejmuje średnią w grupie (stincie) – eliminuje efekty stałe."""
    _, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=x)
    counts = np.bincount(inv)
    return x - (sums / counts)[inv]


# Dodatkowe regresory (np. ilość paliwa w baku N - i) przekazywane przez moduł.
_EXTRA: list[np.ndarray] = []


def _ls_within(basis: list[np.ndarray], y: np.ndarray, groups: np.ndarray):
    yw = _within(y, groups)
    Xw = np.column_stack([_within(b, groups) for b in list(basis) + _EXTRA])
    coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    rss = float(np.sum((yw - Xw @ coef) ** 2))
    _LAST_EXTRA[:] = list(coef[len(basis):])
    return coef[:len(basis)], rss


_LAST_EXTRA: list[float] = []


def _finalize(model, rss, y, age, groups) -> FitResult:
    n = len(y)
    uniq, inv = np.unique(groups, return_inverse=True)
    g = len(uniq)
    resid = y - model.delta(age)
    for b, c in zip(_EXTRA, _LAST_EXTRA):
        resid = resid - c * b
    alphas = np.bincount(inv, weights=resid) / np.bincount(inv)
    k = model.n_params + g + len(_EXTRA)
    rss = max(rss, 1e-12)
    aic = n * np.log(rss / n) + 2 * k
    bic = n * np.log(rss / n) + k * np.log(n)
    dof = max(n - k, 1)
    return FitResult(model, rss, n, g, aic, bic, float(np.sqrt(rss / dof)), alphas,
                     tuple(_LAST_EXTRA[:len(_EXTRA)]))


def fit_linear(age, y, groups) -> FitResult:
    age, y = np.asarray(age, float), np.asarray(y, float)
    coef, rss = _ls_within([age], y, groups)
    return _finalize(LinearDegradation(float(coef[0])), rss, y, age, groups)


def fit_quadratic(age, y, groups) -> FitResult:
    age, y = np.asarray(age, float), np.asarray(y, float)
    coef, rss = _ls_within([age, age ** 2], y, groups)
    return _finalize(QuadraticDegradation(float(coef[0]), float(coef[1])), rss, y, age, groups)


def fit_cliff(age, y, groups, cliff_grid=None) -> FitResult:
    age, y = np.asarray(age, float), np.asarray(y, float)
    if cliff_grid is None:
        hi = max(int(np.max(age)) - 2, 2)
        cliff_grid = np.arange(2, hi + 1)
    best = None
    for c in cliff_grid:
        h = np.maximum(0.0, age - c) ** 2
        if np.allclose(h, 0):
            continue
        coef, rss = _ls_within([age, h], y, groups)
        if coef[1] < 0:      # klif musi pogarszać tempo
            continue
        if best is None or rss < best[0]:
            best = (rss, float(c), coef)
    if best is None:
        lin = fit_linear(age, y, groups)
        return _finalize(CliffDegradation(lin.model.rate, float(np.max(age)) + 1, 0.0),
                         lin.rss, y, age, groups)
    rss, c, coef = best
    return _finalize(CliffDegradation(float(coef[0]), c, float(coef[1])), rss, y, age, groups)


def fit_exponential(age, y, groups, growth_grid=None) -> FitResult:
    age, y = np.asarray(age, float), np.asarray(y, float)
    if growth_grid is None:
        growth_grid = np.geomspace(1e-3, 0.5, 80)
    best = None
    for b in growth_grid:
        coef, rss = _ls_within([np.expm1(b * age)], y, groups)
        if best is None or rss < best[0]:
            best = (rss, float(b), coef)
    rss, b, coef = best
    return _finalize(ExponentialDegradation(float(coef[0]), b), rss, y, age, groups)


FITTERS = {
    "linear": fit_linear,
    "quadratic": fit_quadratic,
    "cliff": fit_cliff,
    "exponential": fit_exponential,
}


def fit_all(age, y, groups, criterion: str = "bic",
            fuel: np.ndarray | None = None) -> tuple[FitResult, dict[str, FitResult]]:
    """Dopasowuje wszystkie modele i wybiera najlepszy wg kryterium (aic/bic/rmse).

    fuel – opcjonalny regresor "paliwo w baku" (N - i). Jego współczynnik
    (efekt paliwa g, [s/okr]) jest estymowany łącznie z degradacją, co usuwa
    współliniowość wieku opony i spalania paliwa w obrębie stintu.
    """
    _EXTRA[:] = [] if fuel is None else [np.asarray(fuel, float)]
    try:
        results = {name: f(age, y, groups) for name, f in FITTERS.items()}
    finally:
        _EXTRA[:] = []
    best = min(results.values(), key=lambda r: getattr(r, criterion))
    return best, results
