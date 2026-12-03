"""Stochastyczne programowanie dynamiczne z neutralizacjami (Safety Car / VSC).

Deterministyczne DP (``optimizer``) planuje wyścig tak, jakby neutralizacja
nie miała nastąpić; na wyjazd SC reaguje dopiero re-planowanie. Tu stan toru
jest częścią modelu – łańcuchem Markowa z trzema stanami:

    GREEN --h_sc(i)--> SC,   GREEN --h_vsc--> VSC,
    SC  --q_sc--> SC  (średni czas trwania 1/(1-q_sc)),   SC --1-q_sc--> GREEN,
    VSC --q_vsc--> VSC,  VSC --1-q_vsc--> GREEN,

z osobnym prawdopodobieństwem SC na 1. okrążeniu (kolizje na starcie).

Stan decyzyjny na końcu okrążenia i: x = (t, a, s, σ) – typ bieżącego kompletu,
jego wiek, wektor użytych kompletów i stan toru na okrążeniu i. Równanie Bellmana
(wartość oczekiwana pozostałego czasu wyścigu):

    W_i(t, a, s, σ) = min{ K_i(t, a, s, σ),                         – zostań na torze
                           P(σ) + min_t' K_i(t', a_t', s + e_t', σ) }  – zjedź na t'

    K_i(t, a, s, σ) = Σ_σ' Pr(σ' | σ) [ τ_{i+1}(t, a, σ') + W_{i+1}(t, a', s, σ') ],

gdzie τ – czas okrążenia (pod SC/VSC ograniczony od dołu tempem neutralizacji),
a' = a + 1 na zielonej fladze i a' = a pod neutralizacją (zużycie pomijalne),
P(σ) – strata na postój zależna od stanu toru (pod SC/VSC mniejsza).
Wynikiem jest *polityka* optymalna w sensie wartości oczekiwanej: m.in.
"zostań dłużej na torze, licząc na tańszy postój pod SC" oraz "zjedź pod SC,
jeśli to się opłaca". Uproszczenia: czas trwania neutralizacji geometryczny
(w symulacji MC – jednostajny), deszcz obsługuje deterministyczne re-planowanie.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .laptime import INF, LapTimeModel
from .models import Condition, RaceScenario, Stint, Strategy
from .montecarlo import GREEN, SC, VSC, RaceState
from .optimizer import DPOptimizer, set_types

STATUSES = (GREEN, VSC, SC)


@dataclass
class StochasticSolution:
    expected_time: float          # E[czas wyścigu] przy polityce optymalnej
    start_type: int               # indeks typu kompletu na start (w liście pełnej)
    nominal: Strategy             # przebieg polityki, gdy neutralizacja nie wystąpi
    solve_time: float


class StochasticDPOptimizer:
    def __init__(self, scenario: RaceScenario, model: LapTimeModel | None = None,
                 known_status: np.ndarray | None = None):
        """known_status – znany z góry przebieg stanu toru (GREEN/VSC/SC dla okrążeń 1..N);
        wtedy rozwiązanie jest optimum "z wiedzą z góry" (punkt odniesienia w analizie co-jeśli)."""
        import time
        t0 = time.perf_counter()
        self.known = None if known_status is None else np.asarray(known_status, dtype=int)
        self.sc = scenario
        self.m = model or LapTimeModel(scenario)
        self.N = self.m.N
        ev, tr, regs = scenario.events, scenario.track, scenario.regulations
        self.all_types = set_types(scenario)
        self.slick_idx = [k for k, t in enumerate(self.all_types) if self.m.slick[t.compound]]
        self.types = [self.all_types[k] for k in self.slick_idx]
        T = len(self.types)
        cap = regs.max_pit_stops + 1
        self.states = [s for s in itertools.product(*[range(t.count + 1) for t in self.types])
                       if sum(s) <= cap]
        self.sidx = {s: j for j, s in enumerate(self.states)}
        S = len(self.states)
        self.nxt = np.full((S, T), -1, dtype=int)
        for j, s in enumerate(self.states):
            for t in range(T):
                s2 = list(s)
                s2[t] += 1
                self.nxt[j, t] = self.sidx.get(tuple(s2), -1)
        comps = [self.types[t].compound for t in range(T)]
        self.valid = np.array([
            sum(s) >= 1 and sum(s) - 1 >= regs.min_pit_stops and
            len({comps[t] for t in range(T) if s[t]}) >= regs.min_dry_compounds
            for s in self.states])
        # --- łańcuch Markowa stanu toru (indeksy 0=GREEN, 1=VSC, 2=SC) ---
        h_sc = ev.sc_hazard(self.N)
        h_vsc = ev.per_lap_hazard(ev.p_vsc, self.N)
        q_sc = 1.0 - 1.0 / max(ev.mean_duration(ev.sc_duration), 1.0)
        q_vsc = 1.0 - 1.0 / max(ev.mean_duration(ev.vsc_duration), 1.0)
        self.Ptrans = np.array([[1 - h_sc - h_vsc, h_vsc, h_sc],
                                [1 - q_vsc, q_vsc, 0.0],
                                [1 - q_sc, 0.0, q_sc]])
        p1 = min(ev.p_sc_lap1, ev.p_safety_car)
        self.p_lap1 = np.array([1 - p1, 0.0, p1])
        if self.known is not None:
            self.p_lap1 = np.eye(3)[STATUSES.index(int(self.known[0]))]
        self.pit = np.array([tr.pit_loss, tr.pit_loss * tr.pit_loss_vsc_factor,
                             tr.pit_loss * tr.pit_loss_sc_factor])
        # --- czasy okrążeń tau[i, σ, t, a] dla okrążeń i = 1..N ---
        A = int(max(t.age for t in self.types) + self.N + 1)
        self.A = A
        ages = np.arange(A)
        lt = np.empty((self.N + 1, 3, T, A))
        lt[0] = INF
        for i in range(1, self.N + 1):
            for t, ty in enumerate(self.types):
                c = ty.compound
                d = self.m.delta[c, np.minimum(ages, self.m.max_age - 1)]
                d = d * (1.0 + self.m.kappa * (self.N - i) / self.N)
                g = self.m.base + self.m.offset[c] + d + self.m.fuel[i - 1]
                g = np.where(ages < self.m.max_laps[c], g, INF)    # limit długości stintu
                lt[i, 0, t] = g
                lt[i, 1, t] = np.maximum(g, self.m.base * ev.vsc_lap_factor)
                lt[i, 2, t] = np.maximum(g, self.m.base * ev.sc_lap_factor)
        self.lt = lt
        self._solve()
        self.solve_time = time.perf_counter() - t0

    # ------------------------------------------------------------------
    def _expect_next(self, i: int, W_next: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """K[t, s, a] = Σ_σ' p(σ') [τ_{i+1}(t, a, σ') + W_{i+1}(t, a', s, σ')] dla rozkładu probs."""
        T, S, A = len(self.types), len(self.states), self.A
        K = np.zeros((T, S, A))
        for k, pr in enumerate(probs):
            if pr <= 0:
                continue
            tau = self.lt[i + 1, k][:, None, :]                       # [T, 1, A]
            if STATUSES[k] == GREEN:                                   # a' = a + 1
                Wn = np.concatenate([W_next[k][:, :, 1:], np.full((T, S, 1), INF)], axis=2)
            else:                                                      # a' = a
                Wn = W_next[k]
            K += pr * (tau + Wn)
        return K

    def _solve(self):
        N, T, S, A = self.N, len(self.types), len(self.states), self.A
        W = np.full((3, T, S, A), INF)
        W[:, :, self.valid, :] = 0.0                                   # koniec wyścigu
        self.pit_now = np.zeros((N, 3, T, S, A), dtype=bool)
        self.pit_to = np.full((N, 3, S), -1, dtype=int)
        age0 = np.array([t.age for t in self.types])
        tt = np.arange(T)
        for i in range(N - 1, 0, -1):                                  # decyzja na końcu okr. i
            Wi = np.empty_like(W)
            for k in range(3):
                probs = (self.Ptrans[k] if self.known is None
                         else np.eye(3)[STATUSES.index(int(self.known[i]))])   # znany stan okr. i+1
                K = self._expect_next(i, W, probs)                     # [T, S, A]
                # wartość zjazdu na typ t' ze stanu s: K[t', nxt[s,t'], a_t']
                cand = np.full((S, T), INF)
                ok = self.nxt >= 0
                js, ts = np.nonzero(ok)
                cand[js, ts] = K[ts, self.nxt[js, ts], age0[ts]]
                best_t = cand.argmin(axis=1)
                best_v = cand[np.arange(S), best_t] + self.pit[k]
                stay = K
                pitv = np.broadcast_to(best_v[None, :, None], K.shape)
                do_pit = pitv < stay
                self.pit_now[i, k] = do_pit
                self.pit_to[i, k] = np.where(np.isfinite(best_v), best_t, -1)
                Wi[k] = np.where(do_pit, pitv, stay)
            W = Wi
        # start wyścigu: wybór kompletu na okr. 1 (stan okr. 1 ~ p_lap1)
        K1 = self._expect_next(0, W, self.p_lap1)                     # [T, S, A]
        j0 = self.sidx[tuple([0] * T)]
        start_vals = np.array([K1[t, self.nxt[j0, t], age0[t]] if self.nxt[j0, t] >= 0 else INF
                               for t in tt])
        t0 = int(start_vals.argmin())
        self.expected_time = float(start_vals[t0])
        self.start_t = t0
        self.nominal = self._nominal_path()

    def _nominal_path(self) -> Strategy:
        """Przebieg polityki, gdy przez cały wyścig trwa zielona flaga."""
        t, a = self.start_t, self.types[self.start_t].age
        s = self.nxt[self.sidx[tuple([0] * len(self.types))], t]
        stints, start = [], 1
        for i in range(1, self.N):
            a += 1
            if self.pit_now[i, 0, t, s, min(a, self.A - 1)]:
                ty = self.types[t]
                stints.append(Stint(self.sc.compounds[ty.compound].name, start, i, ty.age))
                t = int(self.pit_to[i, 0, s])
                s = self.nxt[s, t]
                a, start = self.types[t].age, i + 1
        ty = self.types[t]
        stints.append(Stint(self.sc.compounds[ty.compound].name, start, self.N, ty.age))
        det = LapTimeModel(self.sc)
        st = Strategy(stints)
        st.expected_time = det.strategy_time(st)
        return st

    # ------------------------------------------------------------------
    def solution(self) -> StochasticSolution:
        return StochasticSolution(self.expected_time, self.slick_idx[self.start_t],
                                  self.nominal, self.solve_time)

    def decide(self, lap: int, full_type: int, age: float, full_counts, status: int) -> int | None:
        """Decyzja polityki optymalnej (indeksy typów w liście pełnej) lub None."""
        if full_type not in self.slick_idx:
            return None
        if any(full_counts[k] for k in range(len(full_counts)) if k not in self.slick_idx):
            return None
        t = self.slick_idx.index(full_type)
        s = self.sidx.get(tuple(full_counts[k] for k in self.slick_idx))
        if s is None or lap >= self.N:
            return None
        k = STATUSES.index(status)
        a = min(int(round(age)), self.A - 1)
        if self.pit_now[lap, k, t, s, a]:
            nt = int(self.pit_to[lap, k, s])
            return self.slick_idx[nt] if nt >= 0 else None
        return None


def sc_pit_window(opt: StochasticDPOptimizer):
    """Dla każdego okrążenia planu nominalnego: czy w razie SC / VSC zjechać od razu i na co.

    Zwraca listę słowników {okr., stint, mieszanka, wiek, SC: komplet|None, VSC: komplet|None}.
    """
    rows = []
    t, a = opt.start_t, opt.types[opt.start_t].age
    s = opt.nxt[opt.sidx[tuple([0] * len(opt.types))], t]
    stint = 1
    names = [opt.sc.compounds[ty.compound].name + (f" (używ. {ty.age})" if ty.age else "")
             for ty in opt.types]
    for i in range(1, opt.N):
        a += 1
        aa = min(a, opt.A - 1)
        row = {"okr.": i, "stint": stint, "mieszanka": names[t], "wiek opony": a}
        for k, lbl in ((2, "zjazd pod SC"), (1, "zjazd pod VSC")):
            row[lbl] = names[int(opt.pit_to[i, k, s])] if opt.pit_now[i, k, t, s, aa] else ""
        rows.append(row)
        if opt.pit_now[i, 0, t, s, aa]:
            t = int(opt.pit_to[i, 0, s])
            s = opt.nxt[s, t]
            a = opt.types[t].age
            stint += 1
    return rows


class StochasticDPPolicy:
    """Polityka optymalna stochastycznego DP; w deszczu – deterministyczne re-planowanie."""
    name = "Stochastyczne DP (SC/VSC)"

    def __init__(self, scenario: RaceScenario, opt: StochasticDPOptimizer | None = None,
                 weather_fallback=None):
        from .policies import DPReplanPolicy
        self.sc = scenario
        self.opt = opt or StochasticDPOptimizer(scenario)
        self.fallback = weather_fallback or DPReplanPolicy(scenario)

    def reset(self):
        self.taken_over = False

    def start_type(self) -> int:
        return self.opt.slick_idx[self.opt.start_t]

    def decide(self, s: RaceState) -> int | None:
        if self.taken_over or s.condition == Condition.WET or not self.sc.compounds[s.compound].is_slick:
            self.taken_over = True
            return self.fallback.decide(s)
        return self.opt.decide(s.lap, s.set_type, s.age, s.counts, s.status)
