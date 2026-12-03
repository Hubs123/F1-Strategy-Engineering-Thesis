"""Symulacja Monte Carlo przebiegu wyścigu (zakres pracy, pkt 7).

Źródła niepewności:
  * szum czasu okrążenia (błędy kierowcy, ruch na torze) ~ N(0, sigma),
  * niepewność degradacji: mnożnik log-normalny losowany raz na wyścig i mieszankę,
  * neutralizacje: Safety Car i VSC (hazard na okrążenie, losowy czas trwania),
  * opady deszczu (losowy moment i czas trwania),
  * zmienność czasu postoju oraz nieudane pit stopy.

Strategie oceniane są polityką decyzyjną (``policies``) – sztywny plan
(pętla otwarta), plan z regułą reakcji na SC, albo re-planowanie DP
(pętla zamknięta). Dla porównania strategii stosowane są wspólne liczby
losowe (common random numbers): scenariusz i (zdarzenia, szum) jest
identyczny dla każdej porównywanej strategii, co silnie zmniejsza wariancję
różnic między strategiami.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .laptime import LapTimeModel
from .models import Condition, RaceScenario

GREEN, VSC, SC = 0, 1, 2


@dataclass
class RaceSample:
    """Jedna wylosowana realizacja niepewności (wspólna dla wszystkich strategii)."""
    track_status: np.ndarray       # GREEN/VSC/SC dla każdego okrążenia
    condition: np.ndarray          # 0 = sucho, 1 = mokro
    lap_noise: np.ndarray
    deg_mult: np.ndarray           # mnożnik degradacji per mieszanka
    pit_noise: np.ndarray          # losowy składnik każdego (kolejnego) postoju
    _model: object = None          # cache modelu "prawdziwego" dla tej realizacji

    def true_model(self, scenario: RaceScenario) -> LapTimeModel:
        if self._model is None:
            self._model = LapTimeModel(scenario, deg_multipliers=self.deg_mult)
        return self._model

    @property
    def had_sc(self) -> bool:
        return bool(np.any(self.track_status == SC))

    @property
    def had_rain(self) -> bool:
        return bool(np.any(self.condition == 1))


def sample_race(scenario: RaceScenario, rng: np.random.Generator, max_stops: int = 6) -> RaceSample:
    ev, N = scenario.events, scenario.track.total_laps
    status = np.zeros(N, dtype=int)
    h_sc = ev.sc_hazard(N)
    h_vsc = ev.per_lap_hazard(ev.p_vsc, N)
    lap = 1
    if rng.random() < min(ev.p_sc_lap1, ev.p_safety_car):   # SC po kolizji na starcie
        d = rng.integers(ev.sc_duration[0], ev.sc_duration[1] + 1)
        status[0:d] = SC
        lap = d
    while lap < N:
        if status[lap] == GREEN:
            u = rng.random()
            if u < h_sc:
                d = rng.integers(ev.sc_duration[0], ev.sc_duration[1] + 1)
                status[lap:lap + d] = SC
                lap += d
                continue
            if u < h_sc + h_vsc:
                d = rng.integers(ev.vsc_duration[0], ev.vsc_duration[1] + 1)
                status[lap:lap + d] = np.maximum(status[lap:lap + d], VSC)
                lap += d
                continue
        lap += 1
    cond = np.zeros(N, dtype=int)
    if rng.random() < ev.p_rain:
        start = rng.integers(1, N)
        d = rng.integers(ev.rain_duration[0], ev.rain_duration[1] + 1)
        cond[start:start + d] = 1
    noise = rng.normal(0.0, scenario.driver.lap_time_std, N)
    C = len(scenario.compounds)
    deg_mult = np.exp(rng.normal(0.0, ev.deg_uncertainty, C) - 0.5 * ev.deg_uncertainty ** 2)
    pit_noise = np.abs(rng.normal(0.0, ev.pit_loss_std, max_stops))
    slow = rng.random(max_stops) < ev.p_slow_stop
    pit_noise += slow * rng.uniform(*ev.slow_stop_extra, max_stops)
    return RaceSample(status, cond, noise, deg_mult, pit_noise)


@dataclass
class RaceState:
    lap: int                 # właśnie ukończone okrążenie
    set_type: int            # typ bieżącego kompletu (indeks w optimizer.set_types)
    compound: int
    age: float
    counts: tuple            # liczba użytych kompletów każdego typu (z bieżącym)
    stops: int
    status: int              # stan toru na tym okrążeniu
    condition: Condition


@dataclass
class SimOutcome:
    total_time: float
    stops: int
    pit_laps: list[int]
    compounds: list[str]


@dataclass
class StartState:
    """Stan wyścigu, od którego zaczyna się symulacja (tryb "w trakcie wyścigu").

    lap_done – ostatnie ukończone okrążenie; decyzja o zjeździe podejmowana jest
    na jego końcu (status – stan toru na tym okrążeniu).
    """
    lap_done: int
    set_type: int
    age: float
    counts: tuple
    stops: int
    status: int = 0
    condition: Condition = Condition.DRY


def simulate(scenario: RaceScenario, policy, sample: RaceSample,
             nominal: LapTimeModel | None = None, start: StartState | None = None) -> SimOutcome:
    """Symuluje wyścig dla zadanej polityki i realizacji niepewności.

    Bez `start` – cały wyścig; ze `start` – pozostała część wyścigu od podanego
    stanu (zwracany czas obejmuje tylko okrążenia lap_done+1..N oraz postoje).
    """
    from .optimizer import set_types
    tr, ev = scenario.track, scenario.events
    true_model = sample.true_model(scenario)
    types = set_types(scenario)
    N = tr.total_laps
    policy.reset()
    total = 0.0
    if start is None:
        t_idx = policy.start_type()
        counts = [0] * len(types)
        counts[t_idx] += 1
        c, age, stops = types[t_idx].compound, float(types[t_idx].age), 0
        first_lap = 1
        pit_laps, comps = [], [scenario.compounds[c].name]
    else:
        t_idx, counts, stops = start.set_type, list(start.counts), start.stops
        c, age = types[t_idx].compound, float(start.age)
        first_lap = start.lap_done + 1
        pit_laps, comps = [], [scenario.compounds[c].name]
        if start.lap_done < N:                       # decyzja na końcu bieżącego okrążenia
            st0 = start.status
            new_t = policy.decide(RaceState(start.lap_done, t_idx, c, age, tuple(counts), stops,
                                            st0, start.condition))
            if new_t is not None and counts[new_t] < types[new_t].count:
                loss = tr.pit_loss * (tr.pit_loss_sc_factor if st0 == SC else
                                      tr.pit_loss_vsc_factor if st0 == VSC else 1.0)
                total += loss + sample.pit_noise[min(stops, len(sample.pit_noise) - 1)]
                stops += 1
                t_idx = new_t
                counts[t_idx] += 1
                c, age = types[t_idx].compound, float(types[t_idx].age)
                pit_laps.append(start.lap_done)
                comps.append(scenario.compounds[c].name)
    for lap in range(first_lap, N + 1):
        st = sample.track_status[lap - 1]
        cond = Condition.WET if sample.condition[lap - 1] else Condition.DRY
        t = true_model.lap_time(lap, c, age, cond) + sample.lap_noise[lap - 1]
        if st == SC:
            t = max(t, true_model.base * ev.sc_lap_factor)
            age += ev.sc_tyre_wear_factor
        elif st == VSC:
            t = max(t, true_model.base * ev.vsc_lap_factor)
            age += ev.sc_tyre_wear_factor
        else:
            age += 1.0
        total += t
        if lap == N:
            break
        state = RaceState(lap, t_idx, c, age, tuple(counts), stops, st, cond)
        new_t = policy.decide(state)
        if new_t is not None and counts[new_t] < types[new_t].count:
            loss = tr.pit_loss * (tr.pit_loss_sc_factor if st == SC else
                                  tr.pit_loss_vsc_factor if st == VSC else 1.0)
            loss += sample.pit_noise[min(stops, len(sample.pit_noise) - 1)]
            total += loss
            stops += 1
            t_idx = new_t
            counts[t_idx] += 1
            c, age = types[t_idx].compound, float(types[t_idx].age)
            pit_laps.append(lap)
            comps.append(scenario.compounds[c].name)
    # kara regulaminowa za brak dwóch mieszanek w suchym wyścigu / za mało postojów
    used = {types[k].compound for k in range(len(types)) if counts[k] > 0}
    wet_used = any(not scenario.compounds[u].is_slick for u in used)
    if not wet_used and len(used) < scenario.regulations.min_dry_compounds:
        total += 60.0
    if stops < scenario.regulations.min_pit_stops:
        total += 60.0
    return SimOutcome(total, stops, pit_laps, comps)


@dataclass
class MonteCarloResult:
    name: str
    times: np.ndarray
    stops: np.ndarray
    outcomes: list[SimOutcome] = field(repr=False, default_factory=list)


class MonteCarloSimulator:
    def __init__(self, scenario: RaceScenario, n_sims: int = 1000, seed: int = 2026):
        self.sc = scenario
        self.n = n_sims
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.samples = [sample_race(scenario, rng) for _ in range(n_sims)]

    def run(self, policy, name: str | None = None, keep_outcomes: bool = False) -> MonteCarloResult:
        outs = [simulate(self.sc, policy, s) for s in self.samples]
        return MonteCarloResult(
            name or getattr(policy, "name", "policy"),
            np.array([o.total_time for o in outs]),
            np.array([o.stops for o in outs]),
            outs if keep_outcomes else [],
        )

    def compare(self, policies: dict) -> dict[str, MonteCarloResult]:
        return {name: self.run(p, name) for name, p in policies.items()}
