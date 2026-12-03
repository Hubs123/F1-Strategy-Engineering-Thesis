"""Ocena ryzyka i jakości rekomendacji (zakres pracy, pkt 9 i 11)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .montecarlo import MonteCarloResult


def cvar(x: np.ndarray, alpha: float = 0.95) -> float:
    """Conditional Value at Risk – średnia z najgorszych (1-alpha) wyników."""
    q = np.quantile(x, alpha)
    return float(x[x >= q].mean())


def risk_table(results: dict[str, MonteCarloResult], reference: str | None = None) -> pd.DataFrame:
    """Tabela porównawcza strategii. Zakłada wspólne liczby losowe (ten sam
    indeks symulacji = ten sam scenariusz), więc liczy też P(najlepsza) i żal."""
    names = list(results)
    T = np.vstack([results[n].times for n in names])     # [strategie, symulacje]
    best = T.min(axis=0)
    # remisy (identyczne decyzje -> identyczny czas) dzielone po równo
    ties = np.isclose(T, best[None, :], rtol=0, atol=1e-6)
    win = (ties / ties.sum(axis=0, keepdims=True)).mean(axis=1)
    rows = []
    for k, n in enumerate(names):
        t = T[k]
        rows.append({
            "strategia": n,
            "średnia [s]": t.mean(),
            "odch. std [s]": t.std(ddof=1),
            "błąd std śr. [s]": t.std(ddof=1) / np.sqrt(len(t)),
            "P5 [s]": np.quantile(t, 0.05),
            "mediana [s]": np.median(t),
            "P95 [s]": np.quantile(t, 0.95),
            "CVaR95 [s]": cvar(t),
            "P(najlepsza)": win[k],
            "śr. żal [s]": (t - best).mean(),
            "śr. l. postojów": results[n].stops.mean(),
        })
    df = pd.DataFrame(rows).sort_values("średnia [s]").reset_index(drop=True)
    ref = df.loc[0, "średnia [s]"] if reference is None else df.set_index("strategia").loc[reference, "średnia [s]"]
    df.insert(2, "Δ do najlepszej [s]", df["średnia [s]"] - ref)
    return df


def prediction_error(predicted: float, actual: float) -> float:
    """Błąd względny predykcji czasu wyścigu [%] (miernik z prezentacji)."""
    return abs(predicted - actual) / actual * 100.0


def format_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:06.3f}" if h else f"{m}:{s:06.3f}"


def paired_difference(a: np.ndarray, b: np.ndarray) -> dict:
    """Różnica b - a na tych samych scenariuszach (wspólne liczby losowe):
    średnia, błąd standardowy, 95% przedział ufności, odsetek scenariuszy, w których
    a jest lepsze / gorsze."""
    d = np.asarray(b) - np.asarray(a)
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return {"średnia [s]": float(d.mean()), "błąd std [s]": float(se),
            "95% PU od": float(d.mean() - 1.96 * se), "95% PU do": float(d.mean() + 1.96 * se),
            "a lepsza [%]": float(100 * (d > 1e-6).mean()), "a gorsza [%]": float(100 * (d < -1e-6).mean())}
