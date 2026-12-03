"""Kalibracja parametrów scenariusza na podstawie czystych okrążeń (wyjście clean_laps).

Działa na zwykłym DataFrame – nie wymaga FastF1, więc da się ją testować
na danych syntetycznych.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..degradation import FitResult, fit_all

REFERENCE = "HARD"


def estimate_fuel_effect(laps: pd.DataFrame, total_laps: int) -> float:
    """Efekt paliwa g [s/okr] estymowany łącznie ze wszystkich stintów i mieszanek.

    Model: t = alpha_stint + k_c * age + g * (N - lap). Różne okrążenia startu
    stintów pozwalają rozdzielić spalanie paliwa od degradacji opon.
    """
    if "LapTimeSeconds" not in laps or "LapNumber" not in laps:
        return float("nan")
    y = laps["LapTimeSeconds"].to_numpy(float)
    groups = laps["StintId"].to_numpy()
    cols = [(laps["Compound"] == c).to_numpy(float) * laps["Age"].to_numpy(float)
            for c in sorted(laps["Compound"].unique())]
    cols.append((total_laps - laps["LapNumber"]).to_numpy(float))
    from ..degradation import _within
    X = np.column_stack([_within(c, groups) for c in cols])
    coef, *_ = np.linalg.lstsq(X, _within(y, groups), rcond=None)
    return float(coef[-1])


def fit_compound_models(laps: pd.DataFrame, criterion: str = "bic",
                        max_age: int | None = None, fuel_effect: float | None = None,
                        total_laps: int | None = None) -> dict[str, dict]:
    """Dopasowuje modele degradacji dla każdej mieszanki; zwraca najlepszy + porównanie.

    Jeśli podano fuel_effect, czasy korygowane są o paliwo z tą wartością
    (zamiast stałej 0,06 s/okr. użytej przy wczytywaniu danych).
    """
    laps = laps.copy()
    if fuel_effect is not None and total_laps is not None and "LapTimeSeconds" in laps:
        laps["FuelCorrected"] = laps["LapTimeSeconds"] - fuel_effect * (total_laps - laps["LapNumber"])
    out = {}
    for comp, g in laps.groupby("Compound"):
        if max_age is not None:
            g = g[g["Age"] <= max_age]
        if g["StintId"].nunique() < 3 or len(g) < 20:
            continue
        best, allr = fit_all(g["Age"].values, g["FuelCorrected"].values, g["StintId"].values, criterion)
        intercepts = best.stint_intercepts
        out[comp] = {"best": best, "all": allr, "intercept_median": float(np.median(intercepts)),
                     "n_stints": best.n_groups, "n_laps": best.n_obs}
    return out


def comparison_table(fits: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for comp, f in fits.items():
        for name, r in f["all"].items():
            r: FitResult
            rows.append({"mieszanka": comp, "model": name, "RMSE": r.rmse, "AIC": r.aic,
                         "BIC": r.bic, "n_okr": r.n_obs, "n_stintów": r.n_groups,
                         "wybrany": name == f["best"].model.kind})
    return pd.DataFrame(rows)


def build_scenario_dict(laps: pd.DataFrame, track_name: str, total_laps: int, pit_loss: float,
                        p_sc: float = 0.35, p_vsc: float = 0.3, p_rain: float = 0.05,
                        fuel_effect: float | None = None, criterion: str = "bic") -> dict:
    """Tworzy słownik scenariusza (format JSON z katalogu scenarios/).

    fuel_effect=None -> efekt paliwa estymowany z danych (estimate_fuel_effect).
    """
    if fuel_effect is None:
        fuel_effect = estimate_fuel_effect(laps, total_laps)
        if not np.isfinite(fuel_effect):
            fuel_effect = 0.06
    fits = fit_compound_models(laps, criterion, fuel_effect=fuel_effect, total_laps=total_laps)
    if REFERENCE in fits:
        ref = fits[REFERENCE]["intercept_median"]
    else:
        ref = max(f["intercept_median"] for f in fits.values())
    compounds = []
    for comp in ("SOFT", "MEDIUM", "HARD"):
        if comp not in fits:
            continue
        f = fits[comp]
        compounds.append({"name": comp, "pace_offset": round(f["intercept_median"] - ref, 3),
                          "degradation": f["best"].model.to_dict(), "category": "SLICK",
                          "max_laps": None})
    compounds.append({"name": "INTERMEDIATE", "pace_offset": 0.0,
                      "degradation": {"kind": "linear", "rate": 0.05},
                      "category": "INTERMEDIATE", "max_laps": None})
    return {
        "_opis": "Scenariusz skalibrowany automatycznie z danych FastF1",
        "track": {"name": track_name, "total_laps": int(total_laps), "base_lap_time": round(ref, 3),
                  "pit_loss": round(float(pit_loss), 2), "pit_loss_sc_factor": 0.55,
                  "pit_loss_vsc_factor": 0.65},
        "compounds": compounds,
        "car": {"name": "Średnia stawki", "pace_offset": 0.0, "fuel_effect_per_lap": round(fuel_effect, 4)},
        "driver": {"name": "Kierowca", "pace_offset": 0.0, "tyre_management": 1.0,
                   "lap_time_std": float(np.clip(laps.groupby("StintId")["FuelCorrected"].std().median(), 0.15, 1.0))},
        "events": {"p_safety_car": p_sc, "p_vsc": p_vsc, "p_rain": p_rain},
        "regulations": {"min_dry_compounds": 2, "min_pit_stops": 0, "max_pit_stops": 3},
    }


def neutralisation_probabilities(meta: pd.DataFrame) -> dict:
    """Empiryczne P(>=1 SC), P(>=1 VSC) z tabeli races_meta (np. kilka sezonów jednego toru)."""
    return {"p_safety_car": float((meta["SC"] > 0).mean()),
            "p_vsc": float((meta["VSC"] > 0).mean()),
            "p_rain": float(meta["Wet"].mean())}


# --------------------------------------------------------------------------
# Kalibracja łączna z efektami stałymi kierowca × wyścig (metoda domyślna)
# --------------------------------------------------------------------------

def joint_calibration(laps: pd.DataFrame, total_laps: int | dict, quadratic: bool = False,
                      reference: str = REFERENCE) -> dict:
    """Łączna estymacja różnic tempa mieszanek, degradacji i efektu paliwa.

    Model:  t = beta_{kierowca,wyścig} + o_c + k_c * a [+ q_c * a^2] + g * (N - i) + eps

    Efekt stały beta (kierowca w danym wyścigu) eliminuje różnice tempa
    samochodów/kierowców oraz sezonów, więc o_c porównuje mieszanki u tego
    samego kierowcy. Różne okrążenia rozpoczęcia stintów pozwalają oddzielić
    efekt paliwa g od degradacji. Zwraca współczynniki i błędy standardowe.
    """
    from ..degradation import _within
    d = laps.copy()
    if isinstance(total_laps, dict):
        d["N"] = d["Year"].map(total_laps).astype(float)
    else:
        d["N"] = float(total_laps)
    race = d["Year"].astype(str) if "Year" in d else pd.Series("R", index=d.index)
    if "Event" in d and d["Event"].nunique() > 1:
        race = race + "_" + d["Event"].astype(str)
    d["Group"] = race + "_" + d["Driver"].astype(str)
    comps = [c for c in ("SOFT", "MEDIUM", "HARD") if c in set(d["Compound"])]
    X, names = [], []
    for c in comps:
        if c != reference:
            X.append((d["Compound"] == c).to_numpy(float)); names.append(("off", c))
    age = d["Age"].to_numpy(float)
    for c in comps:
        m = (d["Compound"] == c).to_numpy(float)
        X.append(m * age); names.append(("k", c))
        if quadratic:
            X.append(m * age ** 2); names.append(("q", c))
    X.append((d["N"] - d["LapNumber"]).to_numpy(float)); names.append(("g", ""))
    y = d["LapTimeSeconds"].to_numpy(float)
    grp = d["Group"].to_numpy()
    Xw = np.column_stack([_within(x, grp) for x in X])
    yw = _within(y, grp)
    coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ coef
    n_groups = len(np.unique(grp))
    dof = max(len(y) - len(coef) - n_groups, 1)
    s2 = float(resid @ resid / dof)
    # błędy standardowe odporne na korelację reszt w obrębie stintu (cluster-robust, CR1)
    bread = np.linalg.pinv(Xw.T @ Xw)
    cl = d["StintId"].to_numpy() if "StintId" in d else grp
    _, inv = np.unique(cl, return_inverse=True)
    G = inv.max() + 1
    scores = np.zeros((G, Xw.shape[1]))
    np.add.at(scores, inv, Xw * resid[:, None])
    meat = scores.T @ scores
    corr = G / max(G - 1, 1) * (len(y) - 1) / dof
    se = np.sqrt(np.clip(np.diag(corr * bread @ meat @ bread), 0, None))
    est = {k: (float(v), float(e)) for k, v, e in zip(names, coef, se)}
    # tempo bazowe: efekty stałe grup z najnowszego wyścigu (mediana stawki)
    full = np.column_stack(X) @ coef
    alpha = pd.Series(y - full).groupby(d["Group"].to_numpy()).mean()
    if "Year" in d:
        last = str(d["Year"].max())
        alpha = alpha[alpha.index.str.startswith(last + "_")]
    return {
        "compounds": comps,
        "offset": {c: (est[("off", c)] if ("off", c) in est else (0.0, 0.0)) for c in comps},
        "rate": {c: est[("k", c)] for c in comps},
        "curvature": {c: est[("q", c)] for c in comps} if quadratic else {},
        "fuel_effect": est[("g", "")],
        "base_lap_time": float(alpha.median()),
        "residual_std": float(np.sqrt(s2)),
        "n_laps": len(y), "n_groups": n_groups,
    }


def joint_table(res: dict) -> pd.DataFrame:
    rows = []
    for c in res["compounds"]:
        o, oe = res["offset"][c]
        k, ke = res["rate"][c]
        row = {"mieszanka": c, "Δ tempa [s]": o, "± ": oe, "degradacja [s/okr]": k, "±": ke}
        if res["curvature"]:
            row["krzywizna"] = res["curvature"][c][0]
        rows.append(row)
    return pd.DataFrame(rows)


def track_priors(laps: pd.DataFrame, meta: pd.DataFrame, min_laps: int = 150,
                 min_compound_laps: int = 40, quadratic: bool = True) -> dict:
    """Rozkład a priori parametrów mieszanek z wielu torów (empiryczny Bayes).

    Dla każdego toru wykonywana jest kalibracja łączna; z oszacowań theta_t
    (z błędami se_t) wyznaczana jest średnia mu oraz wariancja między torami
    tau^2 = max(MAD(theta_t)^2 - median(se_t^2), tau_min^2) – odporna wersja metody
    momentów; do priorów wchodzą tylko mieszanki z >= min_compound_laps okrążeniami.
    """
    est: dict[tuple, list] = {}
    for ev, g in laps.groupby("Event"):
        if len(g) < min_laps or g["Compound"].nunique() < 2:
            continue
        m = meta[meta["Event"] == ev]
        total = {int(y): int(n) for y, n in zip(m["Year"], m["TotalLaps"])}
        try:
            r = joint_calibration(g, total, quadratic)
        except Exception:  # noqa: BLE001
            continue
        counts = g["Compound"].value_counts()
        for c in r["compounds"]:
            if counts.get(c, 0) < min_compound_laps:   # zbyt mało danych – pomijamy w priorach
                continue
            if c != REFERENCE:
                est.setdefault(("off", c), []).append(r["offset"][c])
            est.setdefault(("k", c), []).append(r["rate"][c])
            if quadratic:
                est.setdefault(("q", c), []).append(r["curvature"][c])
    pri = {}
    for key, vals in est.items():
        th = np.array([v for v, _ in vals])
        se = np.array([e for _, e in vals])
        ok = np.isfinite(th) & np.isfinite(se) & (se < 5)
        th, se = th[ok], se[ok]
        if len(th) < 3:
            continue
        tau_min = {"off": 0.05, "k": 0.005, "q": 0.0002}[key[0]]
        mad = 1.4826 * float(np.median(np.abs(th - np.median(th))))   # odporny rozrzut
        tau2 = max(mad ** 2 - float(np.median(se ** 2)), tau_min ** 2)
        pri[key] = (float(np.median(th)), tau2, len(th))
    return pri


def shrink(res: dict, priors: dict) -> dict:
    """Ściąga oszacowania toru w stronę średniej z wielu torów.

    theta* = w * theta + (1 - w) * mu,  w = tau^2 / (tau^2 + se^2)
    Parametry słabo zidentyfikowane (duże se, np. rzadko używana SOFT) są
    ściągane mocniej; dobrze zmierzone pozostają prawie bez zmian.
    """
    out = {**res, "offset": dict(res["offset"]), "rate": dict(res["rate"]),
           "curvature": dict(res.get("curvature", {})), "shrinkage": {}}
    for c in res["compounds"]:
        stores = [("off", out["offset"]), ("k", out["rate"])]
        if out["curvature"]:
            stores.append(("q", out["curvature"]))
        for kind, store in stores:
            if kind == "off" and c == REFERENCE:
                continue
            if (kind, c) not in priors:
                continue
            mu, tau2, _ = priors[(kind, c)]
            th, se = store[c]
            w = tau2 / (tau2 + se ** 2)
            store[c] = (w * th + (1 - w) * mu, float(np.sqrt(w) * se))
            out["shrinkage"][(kind, c)] = 1 - w
    return out


def build_scenario_joint(laps: pd.DataFrame, track_name: str, total_laps: int | dict,
                         race_laps: int, pit_loss: float, quadratic: bool = False,
                         p_sc: float = 0.35, p_vsc: float = 0.3, p_rain: float = 0.05,
                         priors: dict | None = None, regulations: dict | None = None,
                         stint_quantile: float = 0.98, stint_margin: float = 1.15) -> dict:
    res = joint_calibration(laps, total_laps, quadratic)
    if priors:
        res = shrink(res, priors)
    # limit długości stintu: nie ekstrapolujemy daleko poza obserwowany wiek opon
    max_age = laps.groupby("Compound")["Age"].quantile(stint_quantile)
    comps = []
    for c in res["compounds"]:
        k = res["rate"][c][0]
        if quadratic:
            deg = {"kind": "quadratic", "rate": k, "curvature": res["curvature"][c][0]}
        else:
            deg = {"kind": "linear", "rate": max(k, 0.0)}
        comps.append({"name": c, "pace_offset": round(res["offset"][c][0], 4), "degradation": deg,
                      "category": "SLICK", "max_laps": int(np.ceil(stint_margin * (max_age[c] + 1)))})
    comps.append({"name": "INTERMEDIATE", "pace_offset": 0.0,
                  "degradation": {"kind": "linear", "rate": 0.05},
                  "category": "INTERMEDIATE", "max_laps": None})
    return {
        "_opis": "Kalibracja łączna (efekty stałe kierowca×wyścig) z danych FastF1",
        "track": {"name": track_name, "total_laps": int(race_laps),
                  "base_lap_time": round(res["base_lap_time"], 3), "pit_loss": round(float(pit_loss), 2),
                  "pit_loss_sc_factor": 0.55, "pit_loss_vsc_factor": 0.65},
        "compounds": comps,
        "car": {"name": "Średnia stawki", "pace_offset": 0.0,
                "fuel_effect_per_lap": round(res["fuel_effect"][0], 4), "fuel_deg_interaction": 0.0},
        "driver": {"name": "Kierowca", "pace_offset": 0.0, "tyre_management": 1.0,
                   "lap_time_std": round(float(np.clip(res["residual_std"], 0.15, 1.0)), 3)},
        "events": {"p_safety_car": p_sc, "p_vsc": p_vsc, "p_rain": p_rain},
        "regulations": {"min_dry_compounds": 2, "min_pit_stops": 0, "max_pit_stops": 3,
                        **(regulations or {})},
    }



# --------------------------------------------------------------------------
# Neutralizacje (Safety Car / VSC) z danych
# --------------------------------------------------------------------------

def neutralisation_model(meta: pd.DataFrame, event: str | None = None,
                         prior_strength: float = 4.0) -> dict:
    """Parametry zdarzeń losowych (RandomEvents) estymowane z kolumny 'Neutralizacje'.

    * P(>=1 SC) i P(>=1 VSC) dla toru – estymator beta-dwumianowy ściągnięty w stronę
      średniej ze wszystkich wyścigów (a priori o sile `prior_strength` wyścigów),
      bo każdy tor ma tylko kilka edycji,
    * P(SC wywołanego na 1.–2. okrążeniu) i rozkład czasu trwania SC/VSC – z całej
      próby (wspólne dla torów).
    Wyścigi mokre są pomijane (neutralizacje z powodu deszczu modeluje osobny proces).
    """
    from .fastf1_loader import parse_periods
    m = meta[~meta["Wet"].astype(bool)].copy()
    if "Neutralizacje" not in m:
        raise ValueError("Brak kolumny 'Neutralizacje' – uruchom ponownie 'fetch' (tryb --offline wystarczy)")
    per = m["Neutralizacje"].apply(parse_periods)
    m["has_sc"] = per.apply(lambda p: any(k == "SC" for k, _, _ in p))
    m["has_vsc"] = per.apply(lambda p: any(k == "VSC" for k, _, _ in p))
    m["sc_start"] = per.apply(lambda p: any(k == "SC" and a <= 2 for k, a, _ in p))
    sc_d = [b - a + 1 for p in per for k, a, b in p if k == "SC"]
    vsc_d = [b - a + 1 for p in per for k, a, b in p if k == "VSC"]

    def shrunk(col, sub):
        p0 = float(m[col].mean())
        k, n = float(sub[col].sum()), len(sub)
        return (k + prior_strength * p0) / (n + prior_strength)

    sub = m[m["Event"] == event] if event else m
    def rng_from(d, default):
        if len(d) < 3:
            return default
        lo, hi = np.percentile(d, [20, 80])
        return (int(max(1, round(lo))), int(max(round(lo), round(hi))))

    return {
        "p_safety_car": round(shrunk("has_sc", sub), 3),
        "p_vsc": round(shrunk("has_vsc", sub), 3),
        "p_sc_lap1": round(float(m["sc_start"].mean()), 3),
        "sc_duration": rng_from(sc_d, (3, 6)),
        "vsc_duration": rng_from(vsc_d, (1, 3)),
        "n_races_track": int(len(sub)),
        "n_races_all": int(len(m)),
        "mean_sc_laps": float(np.mean(sc_d)) if sc_d else float("nan"),
    }
