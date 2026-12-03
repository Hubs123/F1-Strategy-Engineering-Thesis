"""Walidacja na danych historycznych bez przecieku danych (zakres pracy, pkt 10-11).

Dla każdego wyścigu z roku testowego:
  1. kalibracja scenariusza wyłącznie na wcześniejszych, suchych edycjach tego GP,
  2. rekomendacja DP (optimum + ranking typów strategii),
  3. porównanie z rzeczywistymi strategiami: zwycięzcy i "konsensusu stawki"
     (najczęstsza liczba postojów / zestaw mieszanek wśród kierowców, którzy
     przejechali cały dystans).

Rzeczywiste strategie odtwarzane są z czystych okrążeń (laps_*.csv): numer
stintu pochodzi z FastF1, więc liczba postojów jest dokładna nawet gdy krótki
stint został odfiltrowany; mieszanka takiego stintu jest wtedy nieznana.
"""
from __future__ import annotations

import glob
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import json

from .config import SCENARIO_DIR
from .data.calibration import build_scenario_joint, track_priors
from .models import RaceScenario
from .optimizer import DPOptimizer, enumerate_strategies


def load_dataset(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    frames = [pd.read_csv(f) for f in sorted(glob.glob(str(data_dir / "laps_*.csv")))]
    laps = pd.concat([f for f in frames if len(f)], ignore_index=True)
    laps["StintId"] = laps["Year"].astype(str) + "_" + laps["StintId"].astype(str)
    meta = pd.read_csv(data_dir / "races_meta.csv")
    return laps, meta


def load_overrides(path: str | Path | None = None) -> dict:
    p = Path(path) if path else SCENARIO_DIR / "regulamin_wyjatki.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {k: v for k, v in d.items() if not k.startswith("_")}


def race_regulations(overrides: dict, event: str, year: int) -> dict:
    return dict(overrides.get(event, {}).get(str(year), {}))


def dry_laps(laps: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    wet = set(zip(meta.loc[meta["Wet"].astype(bool), "Year"], meta.loc[meta["Wet"].astype(bool), "Event"]))
    mask = [(y, e) not in wet for y, e in zip(laps["Year"], laps["Event"])]
    return laps[mask]


def actual_strategies(laps: pd.DataFrame, total_laps: int) -> pd.DataFrame:
    """Strategie kierowców w jednym wyścigu odtworzone z czystych okrążeń."""
    rows = []
    for drv, dl in laps.groupby("Driver"):
        if dl["LapNumber"].max() < total_laps - 2:   # nie przejechał całego dystansu
            continue
        st = dl.groupby("Stint").agg(c=("Compound", "first"), a=("LapNumber", "min"),
                                     b=("LapNumber", "max")).sort_index()
        n_stints = int(dl["Stint"].max())
        comps = {int(k): v for k, v in st["c"].items()}
        seq = tuple(comps.get(i, "?") for i in range(1, n_stints + 1))
        # okrążenie zjazdu ~ ostatnie czyste okrążenie stintu + 1 (in-lap jest odfiltrowany)
        pits = [int(st.loc[i, "b"]) + 1 for i in range(1, n_stints) if i in st.index]
        rows.append({"driver": drv, "stops": n_stints - 1, "sequence": seq,
                     "compound_set": frozenset(c for c in seq if c != "?"),
                     "first_pit": pits[0] if pits else np.nan})
    return pd.DataFrame(rows)


def _kind(stops: int, cset) -> str:
    return f"{stops}-stop {'/'.join(sorted(c[0] for c in cset))}"


def validate_race(laps: pd.DataFrame, meta: pd.DataFrame, event: str, test_year: int,
                  min_train: int = 2, priors: dict | None = None,
                  overrides: dict | None = None, quadratic: bool = False,
                  tyre_pool: list | None = None, hier_model=None) -> dict | None:
    m_ev = meta[meta["Event"] == event].set_index("Year")
    if test_year not in m_ev.index or bool(m_ev.loc[test_year, "Wet"]):
        return None
    train_years = [y for y in m_ev.index if y < test_year and not bool(m_ev.loc[y, "Wet"])]
    tr = laps[(laps["Event"] == event) & laps["Year"].isin(train_years)]
    if len(train_years) < min_train or tr.empty or tr["Compound"].nunique() < 2:
        return None
    N = int(m_ev.loc[test_year, "TotalLaps"])
    total = {int(y): int(m_ev.loc[y, "TotalLaps"]) for y in train_years}
    pit = float(m_ev.loc[train_years, "PitLossMedian"].median())
    regs = race_regulations(overrides or {}, event, test_year)
    if hier_model is not None:   # model dwupoziomowy (globalny profil × mnożnik toru)
        from .data.hierarchical import build_scenario_hierarchical
        sc_dict = build_scenario_hierarchical(hier_model, tr, event, event, N, pit, regulations=regs)
    else:
        sc_dict = build_scenario_joint(tr, event, total, N, pit, quadratic=quadratic,
                                       priors=priors, regulations=regs)
    if tyre_pool:
        have = {c["name"] for c in sc_dict["compounds"]}
        sc_dict["tyre_sets"] = [t for t in tyre_pool if t["compound"] in have]
    sc = RaceScenario.from_dict(sc_dict)
    best = DPOptimizer(sc).solve()
    ranking = enumerate_strategies(sc)
    kinds = []
    for s in ranking:
        k = _kind(s.n_stops, set(s.compounds))
        if k not in kinds:
            kinds.append(k)
    rec_kind = _kind(best.n_stops, set(best.compounds))

    te = laps[(laps["Event"] == event) & (laps["Year"] == test_year)]
    act = actual_strategies(te, N)
    if act.empty:
        return None
    act["kind"] = [_kind(r.stops, r.compound_set) for r in act.itertuples()]
    field_kind = Counter(act["kind"]).most_common(1)[0][0]
    field_stops = Counter(act["stops"]).most_common(1)[0][0]
    win = meta[(meta["Event"] == event) & (meta["Year"] == test_year)].iloc[0]
    wrow = act[act["driver"] == win.get("Winner_driver")]
    w_kind = wrow["kind"].iloc[0] if len(wrow) else None
    w_stops = int(wrow["stops"].iloc[0]) if len(wrow) else None
    w_pit = wrow["first_pit"].iloc[0] if len(wrow) else np.nan
    t_win = win.get("Winner_race_time_s")
    rec_pit = best.pit_laps[0] if best.pit_laps else np.nan
    return {
        "GP": event.replace(" Grand Prix", ""),
        "lata_kalibracji": ",".join(str(y) for y in train_years),
        "SC_w_teście": int(win["SC"]) > 0 or int(win["VSC"]) > 0,
        "przepisy_specjalne": ", ".join(f"{k}={v}" for k, v in regs.items()),
        "rekomendacja": best.label(),
        "typ_rek": rec_kind,
        "typ_stawki": field_kind,
        "typ_zwycięzcy": w_kind,
        "postoje_rek": best.n_stops,
        "postoje_stawki": field_stops,
        "postoje_zwycięzcy": w_stops,
        "zgodność_postojów_stawka": best.n_stops == field_stops,
        "zgodność_typu_stawka": rec_kind == field_kind,
        "stawka_w_top3_rankingu": field_kind in kinds[:3],
        "zgodność_typu_zwycięzca": rec_kind == w_kind,
        "udział_stawki_z_typem_rek": float((act["kind"] == rec_kind).mean()),
        "1_zjazd_rek": rec_pit,
        "1_zjazd_zwycięzcy": w_pit,
        "błąd_1_zjazdu": abs(rec_pit - w_pit) if np.isfinite(rec_pit) and np.isfinite(w_pit) else np.nan,
        "T_pred_s": best.expected_time,
        "T_zwycięzcy_s": t_win,
        "błąd_czasu_%": (best.expected_time - t_win) / t_win * 100 if pd.notna(t_win) else np.nan,
    }


def validate_all(data_dir: str | Path, test_year: int = 2025, min_train: int = 2,
                 use_priors: bool = True, use_overrides: bool = True,
                 quadratic: bool = False, tyre_pool: list | None = None,
                 model: str = "track") -> pd.DataFrame:
    """model: "track" – kalibracja osobna dla toru (+ ściąganie do średniej, jeśli use_priors),
    "hier" – model dwupoziomowy (globalny profil mieszanek × mnożnik zużycia toru)."""
    laps, meta = load_dataset(data_dir)
    priors = None
    hier = None
    if model == "hier":   # dopasowanie WYŁĄCZNIE na latach treningowych
        from .data.hierarchical import fit_hierarchical
        train = dry_laps(laps[laps["Year"] < test_year], meta)
        tot = {(int(y), e): int(n) for y, e, n in zip(meta["Year"], meta["Event"], meta["TotalLaps"])}
        hier = fit_hierarchical(train, tot)
        use_priors = False
    if use_priors:   # rozkład a priori WYŁĄCZNIE z lat treningowych
        train = dry_laps(laps[laps["Year"] < test_year], meta)
        priors = track_priors(train, meta, quadratic=quadratic)
    overrides = load_overrides() if use_overrides else {}
    rows = []
    for ev in meta.loc[meta["Year"] == test_year, "Event"]:
        try:
            r = validate_race(laps, meta, ev, test_year, min_train, priors, overrides, quadratic,
                              tyre_pool, hier)
        except Exception as e:  # noqa: BLE001
            print(f"[pominięto] {ev}: {e}")
            continue
        if r:
            rows.append(r)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    def agg(d):
        return pd.Series({
            "wyścigi": len(d),
            "zgodność liczby postojów ze stawką [%]": 100 * d["zgodność_postojów_stawka"].mean(),
            "zgodność typu strategii ze stawką [%]": 100 * d["zgodność_typu_stawka"].mean(),
            "strategia stawki w top-3 rankingu [%]": 100 * d["stawka_w_top3_rankingu"].mean(),
            "zgodność typu ze zwycięzcą [%]": 100 * d["zgodność_typu_zwycięzca"].mean(),
            "śr. udział stawki z typem rek. [%]": 100 * d["udział_stawki_z_typem_rek"].mean(),
            "mediana błędu 1. zjazdu [okr.]": d["błąd_1_zjazdu"].median(),
            "śr. |błąd czasu| [%]": d["błąd_czasu_%"].abs().mean(),
        })
    out = {"wszystkie": agg(df),
           "bez SC/VSC": agg(df[~df["SC_w_teście"]]),
           "z SC/VSC": agg(df[df["SC_w_teście"]])}
    return pd.DataFrame(out).round(2)
