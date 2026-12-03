"""Scenariusze "co jeśli" przed wyścigiem (analiza przygotowawcza stratega).

Użytkownik definiuje konkretne zdarzenia – np. "SC od 15. okrążenia przez 4 okr.",
"VSC na 30. okrążeniu", "deszcz od 40. okrążenia" – a system pokazuje dla
każdego scenariusza:
  * czas i przebieg wyścigu przy sztywnym planie, DP z re-planowaniem
    i stochastycznym DP (polityki, które nie znają przyszłości),
  * optimum "z wiedzą z góry" (stochastyczne DP ze znanym przebiegiem stanu toru)
    – dolną granicę osiągalnego czasu,
oraz przegląd: jak czas i decyzja zależą od okrążenia wyjazdu SC.
Scenariusze są deterministyczne (bez szumu), więc różnice wynikają wyłącznie
z decyzji strategicznych.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import RaceScenario, Strategy
from .montecarlo import GREEN, SC, VSC, RaceSample, simulate
from .policies import DPReplanPolicy, FixedPlanPolicy
from .stochastic import StochasticDPOptimizer, StochasticDPPolicy

KINDS = {"SC": SC, "VSC": VSC}


@dataclass
class Event:
    kind: str      # "SC", "VSC" lub "DESZCZ"
    start: int     # pierwsze okrążenie zdarzenia
    laps: int      # czas trwania [okr.]


def forced_sample(sc: RaceScenario, events: list[Event]) -> RaceSample:
    N, C = sc.track.total_laps, len(sc.compounds)
    status = np.zeros(N, dtype=int)
    cond = np.zeros(N, dtype=int)
    for e in events:
        a, b = max(e.start - 1, 0), min(e.start - 1 + e.laps, N)
        if e.kind.upper() in KINDS:
            status[a:b] = np.maximum(status[a:b], KINDS[e.kind.upper()])
        else:
            cond[a:b] = 1
    return RaceSample(status, cond, np.zeros(N), np.ones(C), np.zeros(8))


class _Hindsight:
    """Polityka optimum z wiedzą z góry (stochastyczne DP ze znanym przebiegiem SC/VSC)."""

    def __init__(self, sc, status):
        self.opt = StochasticDPOptimizer(sc, known_status=status)

    def reset(self):
        pass

    def start_type(self):
        return self.opt.slick_idx[self.opt.start_t]

    def decide(self, s):
        return self.opt.decide(s.lap, s.set_type, s.age, s.counts, s.status)


def evaluate_scenario(sc: RaceScenario, events: list[Event], plan: Strategy | None = None,
                      replan: DPReplanPolicy | None = None,
                      stochastic: StochasticDPPolicy | None = None) -> pd.DataFrame:
    replan = replan or DPReplanPolicy(sc)
    plan = plan or replan.plan
    stochastic = stochastic or StochasticDPPolicy(sc, weather_fallback=replan)
    sample = forced_sample(sc, events)
    pols = {"Plan sztywny": FixedPlanPolicy(sc, plan, replan),
            "DP z re-planowaniem": replan,
            "Stochastyczne DP": stochastic}
    if not sample.condition.any():
        pols["Optimum z wiedzą z góry"] = _Hindsight(sc, sample.track_status)
    base_t = simulate(sc, pols["DP z re-planowaniem"], forced_sample(sc, [])).total_time
    rows = []
    for name, p in pols.items():
        o = simulate(sc, p, sample)
        rows.append({"polityka": name, "czas [s]": o.total_time,
                     "Δ vs wyścig bez zdarzeń [s]": o.total_time - base_t,
                     "zjazdy": ", ".join(map(str, o.pit_laps)), "mieszanki": " → ".join(o.compounds)})
    df = pd.DataFrame(rows)
    if "Optimum z wiedzą z góry" in pols:
        ref = df.loc[df["polityka"] == "Optimum z wiedzą z góry", "czas [s]"].iloc[0]
        df["strata do optimum [s]"] = df["czas [s]"] - ref
    return df


def sc_timing_sweep(sc: RaceScenario, kind: str = "SC", laps: int = 4,
                    starts=None) -> pd.DataFrame:
    """Jak czas wyścigu i decyzja zależą od okrążenia wyjazdu neutralizacji."""
    replan = DPReplanPolicy(sc)
    sto = StochasticDPPolicy(sc, weather_fallback=replan)
    plan = replan.plan
    N = sc.track.total_laps
    starts = starts or range(1, N - laps + 1)
    base = {n: simulate(sc, p, forced_sample(sc, [])).total_time
            for n, p in (("Plan sztywny", FixedPlanPolicy(sc, plan, replan)), ("DP z re-planowaniem", replan),
                         ("Stochastyczne DP", sto))}
    rows = []
    for k in starts:
        ev = [Event(kind, k, laps)]
        smp = forced_sample(sc, ev)
        row = {"okr. wyjazdu": k}
        for n, p in (("Plan sztywny", FixedPlanPolicy(sc, plan, replan)), ("DP z re-planowaniem", replan),
                     ("Stochastyczne DP", sto), ("Optimum z wiedzą z góry", _Hindsight(sc, smp.track_status))):
            o = simulate(sc, p, smp)
            row[n] = o.total_time - base.get(n, base["DP z re-planowaniem"])
            if n == "DP z re-planowaniem":
                pit_in = [lp for lp in o.pit_laps if k <= lp < k + laps]
                row["re-plan: zjazd pod neutralizacją"] = bool(pit_in)
        rows.append(row)
    return pd.DataFrame(rows)
