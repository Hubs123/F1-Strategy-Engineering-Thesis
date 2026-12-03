"""Pozyskiwanie i czyszczenie danych wyścigowych z FastF1 (zakres pracy, pkt 1 i 5).

Przeniesione i uporządkowane z ``stare_skrypty/2022-2025.py``. Zmiany względem
prototypu:
  * korekta paliwowa sprowadza czasy do "pustego baku" (spójnie z modelem
    w ``laptime.py``): t_corr = t - g * (N - i),
  * odrzucane są okrążenia pod SC/VSC/żółtą flagą (TrackStatus != '1'),
    okrążenia wjazdowe/wyjazdowe oraz okrążenie startowe,
  * wiek opony liczony od zera: age = TyreLife - 1,
  * zachowywana jest informacja, czy komplet był nowy (FreshTyre).

Moduł wymaga biblioteki ``fastf1`` i dostępu do internetu (pierwsze pobranie),
kolejne wywołania korzystają z cache.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
DEFAULT_CACHE = Path(os.environ.get("F1S_CACHE", Path.home() / ".cache" / "f1strategy-fastf1"))


_CONFIG = {"cache": DEFAULT_CACHE, "offline": False}


def configure(cache_dir: str | Path | None = None, offline: bool = False) -> None:
    """Ustawia katalog cache FastF1 i tryb offline (tylko dane już pobrane)."""
    if cache_dir is not None:
        _CONFIG["cache"] = Path(cache_dir)
    _CONFIG["offline"] = offline


def _ff1():
    import fastf1  # import leniwy – rdzeń systemu działa bez FastF1
    cache = Path(_CONFIG["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    if _CONFIG["offline"]:
        fastf1.Cache.offline_mode(True)
    return fastf1


def load_race(year: int, event: str | int):
    """Wczytuje sesję wyścigu (bez telemetrii – szybciej)."""
    ff1 = _ff1()
    session = ff1.get_session(year, event, "R")
    session.load(telemetry=False, weather=False, messages=False)
    return session


def is_wet_race(session) -> bool:
    comps = set(session.laps["Compound"].dropna().unique())
    return bool(comps & {"INTERMEDIATE", "WET"})


def clean_laps(session, fuel_effect: float = 0.06, traffic_threshold: float = 1.07,
               min_stint_laps: int = 5) -> pd.DataFrame:
    """Zwraca czyste okrążenia zielonej flagi na oponach slick, z korektą paliwową."""
    laps = session.laps
    N = int(session.total_laps or laps["LapNumber"].max())
    df = laps.pick_accurate().pick_wo_box().pick_track_status("1").copy()
    df = df[df["LapNumber"] > 1]
    df = df[df["Compound"].isin(DRY_COMPOUNDS)]
    df["LapTimeSeconds"] = df["LapTime"].dt.total_seconds()
    df = df.dropna(subset=["LapTimeSeconds", "TyreLife", "Stint"])
    # filtr ruchu: okrążenia znacznie wolniejsze od mediany stintu
    med = df.groupby(["Driver", "Stint"])["LapTimeSeconds"].transform("median")
    df = df[df["LapTimeSeconds"] <= med * traffic_threshold]
    df["Age"] = df["TyreLife"].astype(float) - 1.0
    df["FuelCorrected"] = df["LapTimeSeconds"] - fuel_effect * (N - df["LapNumber"])
    df["StintId"] = df["Driver"].astype(str) + "_" + df["Stint"].astype(int).astype(str)
    counts = df.groupby("StintId")["LapNumber"].transform("size")
    df = df[counts >= min_stint_laps]
    cols = ["Driver", "Team", "Compound", "Stint", "StintId", "LapNumber", "Age",
            "FreshTyre", "LapTimeSeconds", "FuelCorrected"]
    out = df[[c for c in cols if c in df.columns]].reset_index(drop=True)
    out.attrs["total_laps"] = N
    return out


def pit_losses(session) -> pd.Series:
    """Szacuje stratę na pit stop: (okr. wjazdowe + wyjazdowe) - 2 * mediana tempa kierowcy.

    Uwzględnia tylko postoje przy zielonej fladze na obu okrążeniach.
    """
    laps = session.laps
    out = []
    for drv, dl in laps.groupby("Driver"):
        dl = dl.sort_values("LapNumber")
        green = dl[(dl["TrackStatus"] == "1") & dl["PitInTime"].isna() & dl["PitOutTime"].isna()]
        if len(green) < 5:
            continue
        ref = green["LapTime"].dt.total_seconds().median()
        for _, inlap in dl[dl["PitInTime"].notna()].iterrows():
            nxt = dl[dl["LapNumber"] == inlap["LapNumber"] + 1]
            if nxt.empty or pd.isna(nxt.iloc[0]["PitOutTime"]):
                continue
            if inlap["TrackStatus"] != "1" or nxt.iloc[0]["TrackStatus"] != "1":
                continue
            t_in = inlap["LapTime"].total_seconds() if pd.notna(inlap["LapTime"]) else np.nan
            t_out = nxt.iloc[0]["LapTime"].total_seconds() if pd.notna(nxt.iloc[0]["LapTime"]) else np.nan
            if np.isfinite(t_in) and np.isfinite(t_out):
                out.append(t_in + t_out - 2 * ref)
    s = pd.Series(out, name="pit_loss")
    return s[(s > 10) & (s < 45)]   # odrzucenie postojów z karą / uszkodzeniem


def neutralisation_periods(session) -> list[tuple[str, int, int]]:
    """Okresy neutralizacji [(rodzaj, pierwsze okr., ostatnie okr.)] wg TrackStatus lidera.

    Kody FastF1: '4' – Safety Car, '6'/'7' – VSC (rozmieszczony / kończący się),
    '5' – czerwona flaga. Rodzaj: 'SC', 'VSC' lub 'RED'.
    """
    laps = session.laps
    lead = (laps.dropna(subset=["Position"]).sort_values(["LapNumber", "Position"])
            .groupby("LapNumber").head(1).sort_values("LapNumber"))
    periods: list[tuple[str, int, int]] = []
    cur = None
    for lap, st in zip(lead["LapNumber"].astype(int), lead["TrackStatus"].fillna("1").astype(str)):
        kind = "RED" if "5" in st else "SC" if "4" in st else "VSC" if ("6" in st or "7" in st) else None
        if cur and kind == cur[0] and lap == cur[2] + 1:
            cur = (cur[0], cur[1], lap)
            continue
        if cur:
            periods.append(cur)
        cur = (kind, lap, lap) if kind else None
    if cur:
        periods.append(cur)
    return periods


def format_periods(periods) -> str:
    return ";".join(f"{k}:{a}-{b}" for k, a, b in periods)


def parse_periods(text) -> list[tuple[str, int, int]]:
    if not isinstance(text, str) or not text:
        return []
    out = []
    for part in text.split(";"):
        k, rng = part.split(":")
        a, b = rng.split("-")
        out.append((k, int(a), int(b)))
    return out


def neutralisations(session) -> dict:
    """Liczba okresów SC i VSC w wyścigu oraz ich przebieg (na podstawie TrackStatus lidera)."""
    per = neutralisation_periods(session)
    laps = session.laps
    return {"sc": sum(k == "SC" for k, _, _ in per), "vsc": sum(k == "VSC" for k, _, _ in per),
            "red": sum(k == "RED" for k, _, _ in per), "periods": per,
            "laps": int(laps["LapNumber"].max())}


def winner_summary(session) -> dict:
    """Rzeczywisty przebieg wyścigu zwycięzcy – do walidacji (rozdz. testów)."""
    res = session.results.sort_values("Position")
    win = res.iloc[0]
    laps = session.laps.pick_drivers(win["Abbreviation"]).sort_values("LapNumber")
    stints = (laps.groupby("Stint")
              .agg(compound=("Compound", "first"), start=("LapNumber", "min"), end=("LapNumber", "max"))
              .reset_index(drop=True))
    return {
        "driver": win["Abbreviation"],
        "race_time_s": float(win["Time"].total_seconds()) if pd.notna(win["Time"]) else None,
        "stints": stints.to_dict("records"),
    }


def _safe_winner(session) -> dict:
    try:
        return {f"Winner_{k}": v for k, v in winner_summary(session).items() if k != "stints"}
    except Exception:  # noqa: BLE001 – wyniki mogą być niedostępne offline
        return {}


def collect_season_data(years, events=None, out_dir: str | Path = "data_out", verbose=True):
    """Pobiera dane wielu wyścigów i zapisuje czyste okrążenia oraz metadane do CSV."""
    ff1 = _ff1()
    offline = _CONFIG["offline"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for year in years:
        sched = ff1.get_event_schedule(year, include_testing=False, backend=None if not offline else "fastf1")
        for _, ev in sched.iterrows():
            name = ev["EventName"]
            if events and name not in events:
                continue
            try:
                s = load_race(year, name)
                wet = is_wet_race(s)
                cl = clean_laps(s)
                cl.insert(0, "Year", year)
                cl.insert(1, "Event", name)
                cl.to_csv(out_dir / f"laps_{year}_{name.replace(' ', '_')}.csv", index=False)
                pl = pit_losses(s)
                ne = neutralisations(s)
                meta.append({"Year": year, "Event": name, "TotalLaps": cl.attrs["total_laps"],
                             "Wet": wet, "PitLossMedian": pl.median() if len(pl) else np.nan,
                             "PitLossN": len(pl), "SC": ne["sc"], "VSC": ne["vsc"],
                             "RED": ne["red"], "Neutralizacje": format_periods(ne["periods"]),
                             **{f"Winner_{k}": v for k, v in winner_summary(s).items() if k != "stints"}})
                if verbose:
                    print(f"[OK] {year} {name}: {len(cl)} okr., pit loss ~{meta[-1]['PitLossMedian']:.1f}s")
            except Exception as e:  # noqa: BLE001 – kontynuujemy mimo błędu jednego GP
                if verbose:
                    print(f"[BŁĄD] {year} {name}: {e}")
    m = pd.DataFrame(meta)
    m.to_csv(out_dir / "races_meta.csv", index=False)
    return m
