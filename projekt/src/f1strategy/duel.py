"""Pojedynek z rywalem: undercut, overcut i walka o pozycję (rozszerzenie modelu).

Model jednego samochodu minimalizuje czas wyścigu "w pustce". Undercut jest
efektem względnym – liczy się pozycja wobec rywala – dlatego potrzebny jest
model dwóch samochodów:

* oba samochody przeżywają te same zdarzenia losowe (SC/VSC, deszcz, mnożnik
  degradacji), ale mają niezależny szum czasów okrążeń,
* samochód jadący w odległości < ``follow_dist`` za rywalem traci
  ``dirty_air`` s/okr. (brudne powietrze, przegrzewanie opon),
* jeżeli na danym okrążeniu byłby szybszy od rywala, próbuje wyprzedzić;
  prawdopodobieństwo sukcesu rośnie z przewagą tempa ponad próg trudności
  wyprzedzania toru:  p = 1 / (1 + exp(-(Δ - θ) / s)),
  w razie niepowodzenia zostaje za rywalem (min. odstęp ``min_gap``),
* na pierwszym okrążeniu nowego kompletu obowiązuje kara za rozgrzewanie
  opon ``outlap_penalty`` (undercut działa, gdy przewaga świeżych opon ją
  przewyższa),
* pod SC/VSC stawka się zbliża: odstęp maleje do ``sc_gap``,
* rywal może bronić się przed undercutem (``rival_cover``): zjeżdża
  okrążenie po nas, jeśli jedzie w odległości < ``cover_gap``.

Wynik: rozkład końcowej różnicy czasu i prawdopodobieństwo ukończenia
przed rywalem dla par strategii oraz "okno undercutu" (przesunięcie
pierwszego zjazdu względem rywala).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import Condition, RaceScenario, Stint, Strategy
from .montecarlo import SC, VSC, RaceSample, sample_race


@dataclass
class DuelParams:
    start_gap: float = 1.5          # odstęp startowy [s]; > 0: rywal przed nami
    rival_pace: float = 0.0         # tempo rywala względem nas [s/okr.]; > 0: rywal wolniejszy
    follow_dist: float = 1.0        # zasięg brudnego powietrza [s]
    dirty_air: float = 0.35         # strata w brudnym powietrzu [s/okr.]
    overtake_threshold: float = 0.8  # wymagana przewaga tempa do wyprzedzenia [s/okr.] (tor)
    overtake_scale: float = 0.25    # "miękkość" progu
    min_gap: float = 0.3            # minimalny odstęp za rywalem [s]
    outlap_penalty: float = 1.0     # kara za rozgrzewanie nowych opon [s]
    sc_gap: float = 0.8             # odstęp po neutralizacji [s]
    rival_cover: bool = False       # rywal kontruje undercut
    cover_gap: float = 3.0          # odstęp, przy którym rywal kontruje [s]
    cover_window: int = 6           # kontra tylko, gdy planowany postój rywala jest w ciągu N okr.


@dataclass
class DuelOutcome:
    final_gap: float      # > 0: ukończyliśmy przed rywalem (o tyle sekund)
    ahead: bool
    overtakes: int


def _lap_time(model, lap, c, age, cond, status, ev):
    t = model.lap_time(lap, c, age, cond)
    if status == SC:
        return max(t, model.base * ev.sc_lap_factor), ev.sc_tyre_wear_factor
    if status == VSC:
        return max(t, model.base * ev.vsc_lap_factor), ev.sc_tyre_wear_factor
    return t, 1.0


def _plan(sc: RaceScenario, strat: Strategy):
    idx = {s.end_lap: (sc.compound_index(n.compound), n.start_age)
           for s, n in zip(strat.stints[:-1], strat.stints[1:])}
    first = strat.stints[0]
    return (sc.compound_index(first.compound), first.start_age), idx


def simulate_duel(sc: RaceScenario, ours: Strategy, rival: Strategy, sample: RaceSample,
                  p: DuelParams, rng: np.random.Generator) -> DuelOutcome:
    ev, tr = sc.events, sc.track
    model = sample.true_model(sc)
    N = tr.total_laps
    noise_r = rng.normal(0.0, sc.driver.lap_time_std, N)
    (ca, aa), pits_a = _plan(sc, ours)
    (cb, ab), pits_b = _plan(sc, rival)
    pits_b = dict(pits_b)
    age = {"A": float(aa), "B": float(ab)}
    comp = {"A": ca, "B": cb}
    fresh = {"A": False, "B": False}
    T = {"A": p.start_gap, "B": 0.0}       # czas na linii mety okrążenia
    overtakes, stop_a = 0, 0
    done_b: list[int] = []
    gap_at_stop = np.inf
    for lap in range(1, N + 1):
        st = sample.track_status[lap - 1]
        cond = Condition.WET if sample.condition[lap - 1] else Condition.DRY
        free = {}
        for k, noise in (("A", sample.lap_noise[lap - 1]), ("B", noise_r[lap - 1])):
            t, wear = _lap_time(model, lap, comp[k], age[k], cond, st, ev)
            t += noise + (p.rival_pace if k == "B" else 0.0)
            if fresh[k] and st not in (SC, VSC):
                t += p.outlap_penalty
            fresh[k] = False
            age[k] += wear
            free[k] = t
        pit_now = {"A": lap in pits_a and lap < N, "B": lap in pits_b and lap < N}
        # obrona rywala przed undercutem: zjazd okrążenie po nas
        if (p.rival_cover and stop_a and lap == stop_a + 1 and not pit_now["B"]
                and gap_at_stop < p.cover_gap and lap < N):
            future = [lp for lp in pits_b if lp > lap]
            recent_b = any(lap - p.cover_window < lp < lap for lp in done_b)
            if future and not recent_b and min(future) - lap <= p.cover_window:
                nxt = min(future)
                pits_b[lap] = pits_b.pop(nxt)
                pit_now["B"] = True
        for k in ("A", "B"):
            if pit_now[k]:
                loss = tr.pit_loss * (tr.pit_loss_sc_factor if st == SC else
                                      tr.pit_loss_vsc_factor if st == VSC else 1.0)
                free[k] += loss
        leader, follower = ("A", "B") if T["A"] < T["B"] else ("B", "A")
        gap0 = T[follower] - T[leader]
        new = {k: T[k] + free[k] for k in ("A", "B")}
        if st in (SC, VSC):
            if not (pit_now["A"] or pit_now["B"]):
                new[follower] = max(new[follower], new[leader] + min(gap0, p.sc_gap))
        elif not (pit_now["A"] or pit_now["B"]) and gap0 < p.follow_dist:
            new[follower] += p.dirty_air
            if new[follower] < new[leader] + p.min_gap:           # szybszy – próba ataku
                adv = free[leader] - (free[follower] + p.dirty_air) + gap0
                p_pass = 1.0 / (1.0 + np.exp(-(adv - p.overtake_threshold) / p.overtake_scale))
                if rng.random() < p_pass:
                    overtakes += 1
                else:
                    new[follower] = new[leader] + p.min_gap
        prev_T, T = T, new
        for k in ("A", "B"):
            if pit_now[k]:
                c, a0 = (pits_a if k == "A" else pits_b)[lap]
                comp[k], age[k], fresh[k] = c, float(a0), True
                if k == "A":
                    stop_a = lap
                    gap_at_stop = abs(prev_T["A"] - prev_T["B"])
                else:
                    done_b.append(lap)
    gap = T["B"] - T["A"]
    return DuelOutcome(gap, gap > 0, overtakes)


class DuelSimulator:
    def __init__(self, sc: RaceScenario, n_sims: int = 500, seed: int = 2026):
        self.sc = sc
        rng = np.random.default_rng(seed)
        self.samples = [sample_race(sc, rng) for _ in range(n_sims)]
        self.seeds = rng.integers(0, 2 ** 31, n_sims)

    def run(self, ours: Strategy, rival: Strategy, p: DuelParams) -> pd.DataFrame:
        rows = []
        for s, sd in zip(self.samples, self.seeds):
            o = simulate_duel(self.sc, ours, rival, s, p, np.random.default_rng(int(sd)))
            rows.append((o.final_gap, o.ahead, o.overtakes))
        return pd.DataFrame(rows, columns=["różnica [s]", "przed rywalem", "wyprzedzenia"])

    def summary(self, df: pd.DataFrame) -> dict:
        return {"P(przed rywalem)": float(df["przed rywalem"].mean()),
                "średnia różnica [s]": float(df["różnica [s]"].mean()),
                "mediana różnicy [s]": float(df["różnica [s]"].median()),
                "śr. liczba wyprzedzeń": float(df["wyprzedzenia"].mean())}


def shift_first_stop(strat: Strategy, shift: int) -> Strategy | None:
    """Ta sama strategia z pierwszym zjazdem przesuniętym o `shift` okrążeń."""
    if strat.n_stops == 0:
        return None
    st = copy.deepcopy(strat.stints)
    new_end = st[0].end_lap + shift
    if new_end < 1 or new_end >= st[1].end_lap:
        return None
    st[0] = Stint(st[0].compound, st[0].start_lap, new_end, st[0].start_age)
    st[1] = Stint(st[1].compound, new_end + 1, st[1].end_lap, st[1].start_age)
    return Strategy(st)


def undercut_window(sc: RaceScenario, rival: Strategy, p: DuelParams, shifts=range(-6, 7),
                    n_sims: int = 300, seed: int = 2026) -> pd.DataFrame:
    """P(ukończenia przed rywalem) w funkcji przesunięcia naszego 1. zjazdu
    względem rywala jadącego tą samą strategią (< 0 – undercut, > 0 – overcut)."""
    sim = DuelSimulator(sc, n_sims, seed)
    rows = []
    for d in shifts:
        ours = shift_first_stop(rival, d)
        if ours is None:
            continue
        df = sim.run(ours, rival, p)
        s = sim.summary(df)
        rows.append({"przesunięcie [okr.]": d, "nasz 1. zjazd": ours.stints[0].end_lap, **s})
    return pd.DataFrame(rows)
