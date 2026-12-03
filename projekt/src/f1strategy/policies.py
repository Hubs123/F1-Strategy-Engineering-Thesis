"""Polityki decyzyjne używane w symulacji Monte Carlo.

* ``FixedPlanPolicy``      – pętla otwarta: ściśle realizuje plan z DP
                             (wyjątek: zmiana pogody -> przejęcie przez re-planowanie).
* ``SafetyCarRulePolicy``  – heurystyka stratega: zjazd pod SC/VSC, jeżeli
                             planowany postój wypada w ciągu `window` okrążeń.
* ``DPReplanPolicy``       – pętla zamknięta: na końcu każdego okrążenia
                             rozwiązuje równanie Bellmana od bieżącego stanu
                             (tani odczyt z tablic DP), uwzględniając zmniejszoną
                             stratę pit stopu pod neutralizacją i bieżące warunki.
"""
from __future__ import annotations

from .models import Condition, RaceScenario, Strategy
from .montecarlo import GREEN, SC, VSC, RaceState
from .optimizer import DPOptimizer


class DPReplanPolicy:
    name = "DP re-planowanie"

    def __init__(self, scenario: RaceScenario, optimizer: DPOptimizer | None = None):
        self.sc = scenario
        self.opt = optimizer or DPOptimizer(scenario)
        self.plan = self.opt.solve(Condition.DRY)

    def reset(self):
        pass

    def start_type(self) -> int:
        st = self.plan.stints[0]
        return self.opt.type_index(st.compound, st.start_age)

    def pit_loss_for(self, status: int) -> float:
        tr = self.sc.track
        if status == SC:
            return tr.pit_loss * tr.pit_loss_sc_factor
        if status == VSC:
            return tr.pit_loss * tr.pit_loss_vsc_factor
        return tr.pit_loss

    def decide(self, s: RaceState) -> int | None:
        d = self.opt.replan(s.lap, s.set_type, s.age, s.counts,
                            self.pit_loss_for(s.status), s.condition)
        return d.next_type if d.pit_now else None


class FixedPlanPolicy:
    def __init__(self, scenario: RaceScenario, strategy: Strategy,
                 weather_fallback: DPReplanPolicy | None = None):
        self.sc = scenario
        self.strategy = strategy
        self.name = f"Plan: {strategy.label()}"
        self.fallback = weather_fallback or DPReplanPolicy(scenario)
        opt = self.fallback.opt
        self.first = opt.type_index(strategy.stints[0].compound, strategy.stints[0].start_age)
        self.pits = {p: opt.type_index(st.compound, st.start_age)
                     for p, st in zip(strategy.pit_laps, strategy.stints[1:])}
        self.reset()

    def reset(self):
        self.taken_over = False

    def start_type(self) -> int:
        return self.first

    def _weather_mismatch(self, s: RaceState) -> bool:
        slick = self.sc.compounds[s.compound].is_slick
        return (s.condition == Condition.WET) == slick

    def decide(self, s: RaceState) -> int | None:
        if self.taken_over or self._weather_mismatch(s):
            self.taken_over = True
            return self.fallback.decide(s)
        return self.pits.get(s.lap)


class SafetyCarRulePolicy(FixedPlanPolicy):
    def __init__(self, scenario, strategy, window: int = 6, weather_fallback=None):
        super().__init__(scenario, strategy, weather_fallback)
        self.window = window
        self.name = f"Plan+SC({window}): {strategy.label()}"

    def reset(self):
        super().reset()
        self.remaining = sorted(self.pits.items())

    def decide(self, s: RaceState) -> int | None:
        if self.taken_over or self._weather_mismatch(s):
            self.taken_over = True
            return self.fallback.decide(s)
        if not self.remaining:
            return None
        lap, comp = self.remaining[0]
        early = s.status != GREEN and 0 <= lap - s.lap <= self.window
        if s.lap == lap or early:
            self.remaining.pop(0)
            return comp
        return None
