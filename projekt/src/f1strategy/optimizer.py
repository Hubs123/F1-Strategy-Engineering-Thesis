"""Programowanie dynamiczne do wyznaczania strategii pit stopów (zakres pracy, pkt 6).

Pula opon na wyścig opisana jest *typami kompletów* t = (mieszanka c_t, wiek
startowy a_t, liczba sztuk n_t), np. (SOFT, 4 okr., 3 szt.) – używane po
kwalifikacjach. Stanem DP jest wektor s = (s_1, ..., s_T) liczby już użytych
kompletów każdego typu; z niego wynika zbiór użytych mieszanek (obowiązek
dwóch mieszanek) i liczba postojów k = sum(s) - 1. Równanie Bellmana:

    V(i, s) = min_{t: s_t < n_t, 1 <= L <= N-i+1} [ C(c_t, i, L, a_t) + P + V(i+L, s + e_t) ]

(dla stintu kończącego wyścig zamiast P + V(...) – warunek końcowy Phi(s + e_t)).
Bez zdefiniowanej puli każda mieszanka ma jeden typ "nowy" bez limitu, co
odpowiada klasycznemu sformułowaniu (zbiór mieszanek + liczba postojów).

Druga formuła – ``optimize_sequence`` / ``enumerate_strategies`` – optymalizuje
tylko okrążenia zjazdów dla ustalonej sekwencji typów kompletów i służy do
budowy rankingu typów strategii (1-stop M-H, 2-stop S-M-S, …).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .laptime import INF, LapTimeModel
from .models import Condition, RaceScenario, Stint, Strategy


@dataclass(frozen=True)
class SetType:
    compound: int     # indeks mieszanki w scenario.compounds
    age: int          # wiek startowy kompletu
    count: int        # liczba dostępnych sztuk


def set_types(scenario: RaceScenario) -> list[SetType]:
    """Lista typów kompletów dla scenariusza (opony deszczowe zawsze dostępne)."""
    cap = scenario.regulations.max_pit_stops + 1
    out: dict[tuple[int, int], int] = {}
    if scenario.tyre_sets is None:
        for i, c in enumerate(scenario.compounds):
            if c.is_slick:
                out[(i, 0)] = cap
    else:
        for ts in scenario.tyre_sets:
            i = scenario.compound_index(ts.compound)
            out[(i, int(ts.age))] = out.get((i, int(ts.age)), 0) + int(ts.count)
    for i, c in enumerate(scenario.compounds):     # opony przejściowe / deszczowe
        if not c.is_slick and (i, 0) not in out:
            out[(i, 0)] = min(2, cap)
    types = [SetType(c, a, min(n, cap)) for (c, a), n in out.items() if n > 0]
    types.sort(key=lambda t: (not scenario.compounds[t.compound].is_slick, t.compound, t.age))
    return types


@dataclass
class ReplanDecision:
    pit_now: bool
    next_type: int | None
    expected_remaining: float


class DPOptimizer:
    def __init__(self, scenario: RaceScenario, model: LapTimeModel | None = None):
        self.sc = scenario
        self.m = model or LapTimeModel(scenario)
        self.N = self.m.N
        self.req = scenario.regulations.min_dry_compounds
        self.kmax = scenario.regulations.max_pit_stops
        self.kmin = scenario.regulations.min_pit_stops
        self.types = set_types(scenario)
        self.T = len(self.types)
        cap = self.kmax + 1
        ranges = [range(t.count + 1) for t in self.types]
        self.states = [s for s in itertools.product(*ranges) if sum(s) <= cap]
        self.sidx = {s: j for j, s in enumerate(self.states)}
        S = len(self.states)
        # przejścia: nxt[j, t] = indeks stanu s + e_t (lub -1)
        self.nxt = np.full((S, self.T), -1, dtype=int)
        for j, s in enumerate(self.states):
            for t in range(self.T):
                s2 = list(s)
                s2[t] += 1
                self.nxt[j, t] = self.sidx.get(tuple(s2), -1)
        self.valid = np.array([self._terminal_ok(s) for s in self.states])
        self._tables: dict = {}

    # ------------------------------------------------------------------
    def _terminal_ok(self, s: tuple) -> bool:
        if sum(s) == 0:
            return False
        if sum(s) - 1 < self.kmin:
            return False
        comps = {self.types[t].compound for t in range(self.T) if s[t] > 0}
        if any(not self.m.slick[c] for c in comps):
            return True                                   # opony deszczowe znoszą obowiązek
        return len(comps) >= self.req

    def type_index(self, compound: int | str, age: int = 0) -> int:
        if isinstance(compound, str):
            compound = self.sc.compound_index(compound)
        best = None
        for k, t in enumerate(self.types):
            if t.compound == compound:
                if best is None or abs(t.age - age) < abs(self.types[best].age - age):
                    best = k
        if best is None:
            raise KeyError(f"Brak kompletu mieszanki {self.sc.compounds[compound].name} w puli")
        return best

    def counts_to_index(self, counts) -> int:
        return self.sidx[tuple(int(x) for x in counts)]

    # ------------------------------------------------------------------
    def _build(self, condition: Condition):
        if condition in self._tables:
            return self._tables[condition]
        N, S, T = self.N, len(self.states), self.T
        pit = self.sc.track.pit_loss
        V = np.full((N + 2, S), INF)
        best_t = np.full((N + 2, S), -1, dtype=int)
        best_L = np.zeros((N + 2, S), dtype=int)
        V[N + 1, self.valid] = 0.0
        term = np.where(self.valid, 0.0, INF)
        usable = [t for t in range(T)
                  if not (condition == Condition.DRY and not self.m.slick[self.types[t].compound])]
        for i in range(N, 0, -1):
            rem = N - i + 1
            L = np.arange(1, rem + 1)
            for t in usable:
                ty = self.types[t]
                cost = self.m.stint_cost(ty.compound, i, L, ty.age, condition)
                if not np.isfinite(cost).any():
                    continue
                for j in range(S):
                    j2 = self.nxt[j, t]
                    if j2 < 0:
                        continue
                    tot = np.full(rem, INF)
                    tot[:-1] = cost[:-1] + pit + V[i + L[:-1], j2]
                    tot[-1] = cost[-1] + term[j2]
                    a = int(np.argmin(tot))
                    if tot[a] < V[i, j]:
                        V[i, j] = tot[a]
                        best_t[i, j] = t
                        best_L[i, j] = L[a]
        self._tables[condition] = (V, best_t, best_L)
        return self._tables[condition]

    def _path(self, i: int, j: int, condition: Condition) -> list[Stint]:
        V, bt, bl = self._build(condition)
        stints = []
        while i <= self.N:
            t, L = bt[i, j], bl[i, j]
            if t < 0:
                raise RuntimeError("Brak dopuszczalnej strategii dla podanej puli opon")
            ty = self.types[t]
            stints.append(Stint(self.sc.compounds[ty.compound].name, i, i + L - 1, ty.age))
            j = self.nxt[j, t]
            i += L
        return stints

    # ------------------------------------------------------------------
    def solve(self, condition: Condition = Condition.DRY) -> Strategy:
        """Optymalna strategia od startu wyścigu (deterministycznie)."""
        V, *_ = self._build(condition)
        j0 = self.sidx[tuple([0] * self.T)]
        t = float(V[1, j0])
        if not np.isfinite(t):
            raise RuntimeError("Brak dopuszczalnej strategii dla podanej puli opon")
        return Strategy(self._path(1, j0, condition), expected_time=t)

    def stint_value(self, i: int, t: int, j: int, condition: Condition = Condition.DRY) -> tuple[float, int]:
        """Najlepszy czas od okrążenia i, gdy nowy stint zaczyna komplet typu t, a przed jego
        założeniem użyte są komplety j (indeks stanu). Zwraca (czas, długość stintu)."""
        V, *_ = self._build(condition)
        j2 = self.nxt[j, t]
        if j2 < 0 or i > self.N:
            return INF, 0
        rem = self.N - i + 1
        L = np.arange(1, rem + 1)
        ty = self.types[t]
        cost = self.m.stint_cost(ty.compound, i, L, ty.age, condition)
        tot = np.full(rem, INF)
        tot[:-1] = cost[:-1] + self.sc.track.pit_loss + V[i + L[:-1], j2]
        tot[-1] = cost[-1] + (0.0 if self.valid[j2] else INF)
        a = int(np.argmin(tot))
        return float(tot[a]), int(L[a])

    def replan(self, lap_done: int, set_type: int, age: float, counts, pit_loss_now: float,
               condition: Condition = Condition.DRY,
               pit_loss_future: float | None = None) -> ReplanDecision:
        """Decyzja na końcu okrążenia `lap_done`: zjechać teraz czy kontynuować?

        `counts` – liczba użytych kompletów każdego typu (łącznie z bieżącym).
        Rozważa kontynuację obecnego stintu o L >= 0 okrążeń; L = 0 oznacza pit
        stop natychmiast (ze stratą `pit_loss_now`, np. zmniejszoną pod SC).
        """
        V, bt, _ = self._build(condition)
        N = self.N
        pit_f = self.sc.track.pit_loss if pit_loss_future is None else pit_loss_future
        j = self.counts_to_index(counts)
        rem = N - lap_done
        if rem <= 0:
            return ReplanDecision(False, None, 0.0)
        c = self.types[set_type].compound
        a0 = int(round(age))
        L = np.arange(0, rem + 1)
        cont = np.zeros(rem + 1)
        cont[1:] = self.m.stint_cost(c, lap_done + 1, L[1:], a0, condition)
        tot = np.full(rem + 1, INF)
        pits = np.where(L[:-1] == 0, pit_loss_now, pit_f)
        tot[:-1] = cont[:-1] + pits + V[lap_done + L[:-1] + 1, j]
        tot[-1] = cont[-1] + (0.0 if self.valid[j] else INF)
        a = int(np.argmin(tot))
        if a == 0 and np.isfinite(tot[0]):
            return ReplanDecision(True, int(bt[lap_done + 1, j]), float(tot[0]))
        return ReplanDecision(False, None, float(tot[a]))


# ----------------------------------------------------------------------
# DP dla ustalonej sekwencji kompletów + ranking strategii
# ----------------------------------------------------------------------

def _valid_sequence(scenario: RaceScenario, types: list[SetType], seq: tuple[int, ...]) -> bool:
    regs = scenario.regulations
    n_stops = len(seq) - 1
    if n_stops < regs.min_pit_stops or n_stops > regs.max_pit_stops:
        return False
    used = np.bincount(seq, minlength=len(types))
    if any(used[t] > types[t].count for t in range(len(types))):
        return False
    comps = [scenario.compounds[types[t].compound] for t in seq]
    if any(not c.is_slick for c in comps):
        return True
    return len({c.name for c in comps}) >= regs.min_dry_compounds


def optimize_sequence(model: LapTimeModel, seq, pit_loss: float,
                      condition: Condition = Condition.DRY,
                      types: list[SetType] | None = None) -> Strategy | None:
    """Optymalne okrążenia zjazdów dla zadanej sekwencji typów kompletów
    (lub indeksów mieszanek, gdy `types` = None – komplety nowe)."""
    if types is None:
        types = [SetType(c, 0, 99) for c in range(model.C)]
    N, n = model.N, len(seq)
    G = np.full((n + 1, N + 2), INF)
    arg = np.zeros((n + 1, N + 2), dtype=int)
    G[n, N + 1] = 0.0
    for j in range(n - 1, -1, -1):
        ty = types[seq[j]]
        last = j == n - 1
        for i in range(N, 0, -1):
            rem = N - i + 1
            if last:
                G[j, i] = float(model.stint_cost(ty.compound, i, rem, ty.age, condition))
                arg[j, i] = rem
                continue
            min_after = n - 1 - j
            if rem - min_after < 1:
                continue
            L = np.arange(1, rem - min_after + 1)
            tot = model.stint_cost(ty.compound, i, L, ty.age, condition) + pit_loss + G[j + 1, i + L]
            a = int(np.argmin(tot))
            G[j, i], arg[j, i] = tot[a], L[a]
    if not np.isfinite(G[0, 1]):
        return None
    stints, i = [], 1
    for j, t in enumerate(seq):
        L = arg[j, i]
        ty = types[t]
        stints.append(Stint(model.sc.compounds[ty.compound].name, i, i + L - 1, ty.age))
        i += L
    return Strategy(stints, expected_time=float(G[0, 1]))


def enumerate_strategies(scenario: RaceScenario, model: LapTimeModel | None = None,
                         max_stops: int | None = None, slicks_only: bool = True,
                         condition: Condition = Condition.DRY) -> list[Strategy]:
    """Najlepszy wariant każdej dopuszczalnej sekwencji kompletów, posortowane."""
    model = model or LapTimeModel(scenario)
    max_stops = scenario.regulations.max_pit_stops if max_stops is None else max_stops
    types = set_types(scenario)
    idx = [k for k, t in enumerate(types) if model.slick[t.compound] or not slicks_only]
    out = []
    for n in range(1, max_stops + 2):
        for seq in itertools.product(idx, repeat=n):
            if not _valid_sequence(scenario, types, seq):
                continue
            st = optimize_sequence(model, seq, scenario.track.pit_loss, condition, types)
            if st is not None:
                out.append(st)
    out.sort(key=lambda s: s.expected_time)
    # usuń duplikaty (ta sama sekwencja mieszanek/wieków i okrążeń)
    seen, uniq = set(), []
    for s in out:
        key = s.label()
        if key not in seen:
            seen.add(key)
            uniq.append(s)
    return uniq
