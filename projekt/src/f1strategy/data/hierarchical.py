"""Model dwupoziomowy degradacji: profil mieszanek globalny + mnożnik zużycia toru.

Kalibracja osobna dla każdego toru ma mało danych (kilka edycji, mało stintów
na SOFT), a wybór mieszanki nie jest losowy (MEDIUM najczęściej w 1. stincie),
co na części torów daje niefizyczne wyniki (np. nowa MEDIUM wolniejsza od HARD).
Analiza danych 2022–2025 pokazuje jednak, że degradacje mieszanek są silnie
skorelowane między torami (r ≈ 0,75): tor "mnoży" zużycie wszystkich mieszanek.
Stąd model:

    t_{l} = β_{kierowca,wyścig} + o_c + s_tor · κ_c · a_l + g_tor · (N - i_l) + ε_l

* o_c  – różnica tempa nowej mieszanki względem HARD (globalna, ze wszystkich torów),
* κ_c  – profil degradacji mieszanki (globalny, κ_MEDIUM = 1),
* s_tor – mnożnik zużycia opon na torze (jeden parametr na tor, estymowany
          z okrążeń na wszystkich mieszankach naraz),
* g_tor – efekt paliwa na torze,
* β     – efekty stałe kierowca × wyścig (usuwane transformacją within).

Iloczyn s·κ jest dwuliniowy, więc parametry wyznaczane są naprzemiennymi
najmniejszymi kwadratami (ALS): przy ustalonym κ model jest liniowy względem
(o, s, g), a przy ustalonym s – względem (o, κ, g). Każdy krok nie zwiększa
sumy kwadratów reszt, więc procedura jest zbieżna (do minimum lokalnego).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..degradation import _within

COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
REFERENCE = "HARD"


@dataclass
class HierarchicalModel:
    offset: dict              # o_c [s/okr.]
    kappa: dict               # κ_c (κ_MEDIUM = 1)
    severity: dict            # s_tor
    fuel: dict                # g_tor [s/okr.]
    base: dict                # tempo bazowe toru (najnowszy rok) [s]
    resid_std: float
    n_laps: int
    n_iter: int
    rss_history: list = field(default_factory=list)

    def rate(self, event: str, compound: str) -> float:
        return max(self.severity.get(event, 1.0) * self.kappa[compound], 0.0)

    def table(self) -> pd.DataFrame:
        rows = [{"tor": e.replace(" Grand Prix", ""), "mnożnik zużycia": s,
                 **{f"deg {c} [s/okr.]": s * self.kappa[c] for c in self.kappa},
                 "efekt paliwa": self.fuel.get(e)} for e, s in self.severity.items()]
        return pd.DataFrame(rows).sort_values("mnożnik zużycia").reset_index(drop=True)


def fit_hierarchical(laps: pd.DataFrame, total_laps: dict, n_iter: int = 50, tol: float = 1e-7,
                     min_laps_track: int = 150) -> HierarchicalModel:
    """Estymacja modelu dwupoziomowego.

    laps – czyste okrążenia (kolumny: Year, Event, Driver, Compound, Age, LapNumber,
    LapTimeSeconds); total_laps – {(rok, GP): liczba okrążeń wyścigu}.
    """
    d = laps[laps["Compound"].isin(COMPOUNDS)].copy()
    cnt = d.groupby("Event").size()
    d = d[d["Event"].isin(cnt[cnt >= min_laps_track].index)]
    d["N"] = [total_laps[(int(y), e)] for y, e in zip(d["Year"], d["Event"])]
    grp = (d["Year"].astype(str) + "|" + d["Event"] + "|" + d["Driver"].astype(str)).to_numpy()
    events = sorted(d["Event"].unique())
    ev_idx = d["Event"].map({e: k for k, e in enumerate(events)}).to_numpy()
    comps = [c for c in COMPOUNDS if c in set(d["Compound"])]
    c_idx = d["Compound"].map({c: k for k, c in enumerate(comps)}).to_numpy()
    age = d["Age"].to_numpy(float)
    fuel = (d["N"] - d["LapNumber"]).to_numpy(float)
    y = d["LapTimeSeconds"].to_numpy(float)
    E, C = len(events), len(comps)

    W = lambda x: _within(np.asarray(x, float), grp)  # noqa: E731
    yw = W(y)
    off_cols = [W(c_idx == k) for k, c in enumerate(comps) if c != REFERENCE]
    off_names = [c for c in comps if c != REFERENCE]
    fuel_cols = [W((ev_idx == e) * fuel) for e in range(E)]

    kappa = np.ones(C)
    s = np.full(E, 0.05)
    rss_hist = []
    for it in range(n_iter):
        # krok A: κ ustalone -> (o, s, g)
        sev_cols = [W((ev_idx == e) * kappa[c_idx] * age) for e in range(E)]
        X = np.column_stack(off_cols + sev_cols + fuel_cols)
        coef, *_ = np.linalg.lstsq(X, yw, rcond=None)
        s = coef[len(off_cols):len(off_cols) + E]
        # krok B: s ustalone -> (o, κ, g)
        kap_cols = [W((c_idx == k) * s[ev_idx] * age) for k in range(C)]
        X = np.column_stack(off_cols + kap_cols + fuel_cols)
        coef, *_ = np.linalg.lstsq(X, yw, rcond=None)
        kappa = coef[len(off_cols):len(off_cols) + C]
        # normalizacja skali: κ_MEDIUM = 1 (iloczyn s·κ bez zmian)
        ref = kappa[comps.index("MEDIUM")] if "MEDIUM" in comps else kappa[0]
        kappa, s = kappa / ref, s * ref
        rss = float(np.sum((yw - X @ coef) ** 2))
        rss_hist.append(rss)
        if it > 0 and abs(rss_hist[-2] - rss) < tol * rss:
            break
    offs = dict(zip(off_names, coef[:len(off_cols)]))
    offs[REFERENCE] = 0.0
    g = coef[len(off_cols) + C:]
    # tempo bazowe toru: średnie efekty grup z najnowszego roku (reszty bez efektów modelu)
    pred = np.array([offs[comps[k]] for k in c_idx]) + s[ev_idx] * kappa[c_idx] * age + g[ev_idx] * fuel
    alpha = pd.Series(y - pred).groupby(grp).mean()
    a_df = pd.DataFrame({"g": alpha.index, "a": alpha.values})
    a_df[["Year", "Event", "Driver"]] = a_df["g"].str.split("|", expand=True)
    base = {}
    for e, sub in a_df.groupby("Event"):
        last = sub["Year"].max()
        base[e] = float(sub.loc[sub["Year"] == last, "a"].median())
    n_groups = len(np.unique(grp))
    dof = max(len(y) - (len(off_cols) + 2 * E + C) - n_groups, 1)
    return HierarchicalModel(
        offset={c: float(offs[c]) for c in comps}, kappa={c: float(kappa[k]) for k, c in enumerate(comps)},
        severity={e: float(s[k]) for k, e in enumerate(events)}, fuel={e: float(g[k]) for k, e in enumerate(events)},
        base=base, resid_std=float(np.sqrt(rss_hist[-1] / dof)), n_laps=len(y), n_iter=len(rss_hist),
        rss_history=rss_hist)


def build_scenario_hierarchical(model: HierarchicalModel, event_laps: pd.DataFrame, event: str,
                                track_name: str, race_laps: int, pit_loss: float,
                                p_sc: float = 0.35, p_vsc: float = 0.3, p_rain: float = 0.05,
                                regulations: dict | None = None,
                                stint_quantile: float = 0.98, stint_margin: float = 1.15) -> dict:
    """Scenariusz (format JSON) dla toru z modelu dwupoziomowego.

    Mieszanki: te, które wystąpiły na torze w danych (jak w kalibracji per tor).
    Tor nieobecny w danych: mnożnik zużycia = mediana torów, paliwo = mediana.
    """
    s_med = float(np.median(list(model.severity.values())))
    g_med = float(np.median(list(model.fuel.values())))
    sev = model.severity.get(event, s_med)
    present = [c for c in COMPOUNDS if c in set(event_laps["Compound"])] or list(model.offset)
    max_age = event_laps.groupby("Compound")["Age"].quantile(stint_quantile)
    comps = []
    for c in present:
        comps.append({"name": c, "pace_offset": round(model.offset[c], 4),
                      "degradation": {"kind": "linear", "rate": max(sev * model.kappa[c], 0.0)},
                      "category": "SLICK",
                      "max_laps": int(np.ceil(stint_margin * (max_age.get(c, 30) + 1)))})
    comps.append({"name": "INTERMEDIATE", "pace_offset": 0.0, "degradation": {"kind": "linear", "rate": 0.05},
                  "category": "INTERMEDIATE", "max_laps": None})
    return {
        "_opis": "Model dwupoziomowy: globalny profil mieszanek × mnożnik zużycia toru (dane FastF1)",
        "track": {"name": track_name, "total_laps": int(race_laps),
                  "base_lap_time": round(model.base.get(event, float("nan")), 3),
                  "pit_loss": round(float(pit_loss), 2), "pit_loss_sc_factor": 0.55, "pit_loss_vsc_factor": 0.65},
        "compounds": comps,
        "car": {"name": "Średnia stawki", "pace_offset": 0.0,
                "fuel_effect_per_lap": round(model.fuel.get(event, g_med), 4), "fuel_deg_interaction": 0.0},
        "driver": {"name": "Kierowca", "pace_offset": 0.0, "tyre_management": 1.0,
                   "lap_time_std": round(float(np.clip(model.resid_std, 0.15, 1.0)), 3)},
        "events": {"p_safety_car": p_sc, "p_vsc": p_vsc, "p_rain": p_rain},
        "regulations": {"min_dry_compounds": 2, "min_pit_stops": 0, "max_pit_stops": 3, **(regulations or {})},
        "_mnoznik_zuzycia": sev,
    }
