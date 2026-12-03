"""Deterministyczny model czasu okrążenia (zakres pracy, pkt 4).

    t(i, c, a, w) = t_base + o_car + o_drv + o_c + m_drv * d_c(a) * (1 + k * phi_i)
                    + g * (N - i) + p(c, w),          phi_i = (N - i) / N

i – numer okrążenia (1..N), c – mieszanka, a – wiek opony (0 = nowa),
w – warunki (sucho/mokro), g – zysk czasu na okrążenie wynikający ze spalania
paliwa (masa maleje liniowo, na ostatnim okrążeniu bak ~pusty), k – interakcja
masy paliwa z degradacją (cięższy bolid szybciej zużywa opony), p – kara za
mieszankę niedopasowaną do warunków. Bez interakcji (k = 0) koszt wyścigu nie
zależy od kolejności stintów; interakcja sprawia, że kolejność ma znaczenie.

Model udostępnia sumy skumulowane, dzięki którym koszt całego stintu
liczony jest w O(1) – to klucz do szybkości programowania dynamicznego.
"""
from __future__ import annotations

import numpy as np

from .models import Condition, RaceScenario

INF = float("inf")


class LapTimeModel:
    def __init__(self, scenario: RaceScenario, deg_multipliers: np.ndarray | None = None):
        self.sc = scenario
        self.N = scenario.track.total_laps
        self.C = len(scenario.compounds)
        tr, car, drv = scenario.track, scenario.car, scenario.driver
        self.base = tr.base_lap_time + car.pace_offset + drv.pace_offset
        self.g = car.fuel_effect_per_lap
        mult = np.ones(self.C) if deg_multipliers is None else np.asarray(deg_multipliers, float)
        max_age = self.N + 60  # zapas na opony używane
        self.max_age = max_age
        # delta[c, a] oraz sumy skumulowane D[c, k] = sum_{a<k} delta[c, a]
        self.delta = np.zeros((self.C, max_age))
        for ci, comp in enumerate(scenario.compounds):
            self.delta[ci] = mult[ci] * drv.tyre_management * comp.degradation.delta(
                np.arange(max_age, dtype=float))
        self.D = np.concatenate([np.zeros((self.C, 1)), np.cumsum(self.delta, axis=1)], axis=1)
        ages = np.arange(max_age, dtype=float)
        self.DA = np.concatenate([np.zeros((self.C, 1)), np.cumsum(self.delta * ages, axis=1)], axis=1)
        self.kappa = car.fuel_deg_interaction
        self.offset = np.array([c.pace_offset for c in scenario.compounds])
        lim = scenario.regulations.max_stint_laps or self.N
        self.max_laps = np.array([min(c.max_laps or self.N, lim) for c in scenario.compounds])
        # paliwo: F[k] = sum_{i=1}^{k} g*(N-i)
        laps = np.arange(1, self.N + 1)
        self.fuel = self.g * (self.N - laps)
        self.F = np.concatenate([[0.0], np.cumsum(self.fuel)])
        self.slick = np.array([c.is_slick for c in scenario.compounds])
        pen = scenario.wet_penalties
        self._penalty = {cond: np.array([pen[c.category.value][cond.value] for c in scenario.compounds])
                         for cond in Condition}

    # ------------------------------------------------------------------
    def condition_penalty(self, condition: Condition) -> np.ndarray:
        return self._penalty[condition]

    def lap_time(self, lap: int, c: int, age: float, condition: Condition = Condition.DRY) -> float:
        """Czas pojedynczego okrążenia (wiek może być ułamkowy – interpolacja)."""
        a0 = int(np.floor(age))
        frac = age - a0
        a0 = min(a0, self.max_age - 2)
        d = (1 - frac) * self.delta[c, a0] + frac * self.delta[c, a0 + 1]
        d *= 1.0 + self.kappa * (self.N - lap) / self.N
        return (self.base + self.offset[c] + d + self.fuel[lap - 1]
                + self.condition_penalty(condition)[c])

    def stint_cost(self, c: int, start_lap: int, length: np.ndarray | int, start_age: int = 0,
                   condition: Condition = Condition.DRY) -> np.ndarray:
        """Łączny czas stintu mieszanką c od okrążenia start_lap przez `length` okrążeń."""
        L = np.asarray(length)
        end_age = np.minimum(start_age + L, self.max_age)
        dD = self.D[c, end_age] - self.D[c, start_age]
        dDA = self.DA[c, end_age] - self.DA[c, start_age]
        # sum_a d(a) * (1 + k*(N - i)/N),  i = start_lap + (a - start_age)
        deg = (1.0 + self.kappa * (self.N - start_lap + start_age) / self.N) * dD \
            - self.kappa / self.N * dDA
        cost = (L * (self.base + self.offset[c] + self.condition_penalty(condition)[c])
                + deg
                + self.F[start_lap - 1 + L] - self.F[start_lap - 1])
        too_long = (start_age + L) > self.max_laps[c]
        return np.where(too_long, INF, cost)

    def strategy_time(self, strategy, pit_loss: float | None = None,
                      condition: Condition = Condition.DRY) -> float:
        """Deterministyczny czas wyścigu dla podanej strategii."""
        pit = self.sc.track.pit_loss if pit_loss is None else pit_loss
        total = 0.0
        for k, st in enumerate(strategy.stints):
            ci = self.sc.compound_index(st.compound)
            total += float(self.stint_cost(ci, st.start_lap, st.length, 0, condition))
            if k < len(strategy.stints) - 1:
                total += pit
        return total
