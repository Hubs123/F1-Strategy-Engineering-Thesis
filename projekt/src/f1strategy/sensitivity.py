"""Analiza wrażliwości rekomendacji na zmiany parametrów (zakres pracy, pkt 11)."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .degradation import ScaledDegradation
from .models import RaceScenario
from .optimizer import DPOptimizer


def _with_param(sc: RaceScenario, param: str, value: float) -> RaceScenario:
    s = copy.deepcopy(sc)
    if param == "pit_loss":
        s.track.pit_loss = value
    elif param == "deg_scale":
        for c in s.compounds:
            c.degradation = ScaledDegradation(c.degradation, value)
    elif param == "fuel_effect":
        s.car.fuel_effect_per_lap = value
    elif param.startswith("offset:"):
        s.compounds[s.compound_index(param.split(":", 1)[1])].pace_offset = value
    else:
        raise ValueError(param)
    return s


def sweep(sc: RaceScenario, param: str, values) -> pd.DataFrame:
    """Dla każdej wartości parametru wyznacza optymalną strategię DP."""
    rows = []
    for v in values:
        st = DPOptimizer(_with_param(sc, param, float(v))).solve()
        rows.append({"parametr": param, "wartość": v, "strategia": st.label(),
                     "postoje": st.n_stops, "czas [s]": st.expected_time})
    return pd.DataFrame(rows)


def robustness(sc: RaceScenario, param: str, rel_range: float = 0.2, n: int = 9,
               base_value: float | None = None) -> float:
    """Odsetek wartości parametru w przedziale ±rel_range, dla których typ
    strategii (sekwencja mieszanek + liczba postojów) nie zmienia się."""
    if base_value is None:
        base_value = {"pit_loss": sc.track.pit_loss, "deg_scale": 1.0,
                      "fuel_effect": sc.car.fuel_effect_per_lap}[param]
    vals = base_value * np.linspace(1 - rel_range, 1 + rel_range, n)
    df = sweep(sc, param, vals)
    kind = df["strategia"].str.split(" \\[").str[0]
    ref = DPOptimizer(sc).solve().label().split(" [")[0]
    return float((kind == ref).mean())
