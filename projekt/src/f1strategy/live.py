"""Tryb "w trakcie wyścigu": ciągła ponowna ocena strategii od bieżącego stanu.

Strateg podaje sytuację na końcu okrążenia (okrążenie, mieszanka i wiek opon,
użyte wcześniej komplety, stan toru), a system:

1. aktualizuje model degradacji na podstawie obserwowanych czasów okrążeń
   (``estimate_deg_multiplier``),
2. wylicza opcje strategiczne – "zjedź teraz na X", "zjedź na okrążeniu L",
   "jedź do mety", a także polityki reagujące na bieżąco (DP z re-planowaniem,
   stochastyczne DP) – wraz z deterministycznym czasem pozostałej części wyścigu
   (programowanie dynamiczne od bieżącego stanu) i rozkładem wyniku z symulacji
   Monte Carlo pozostałej części wyścigu (wspólne liczby losowe).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .degradation import ScaledDegradation
from .laptime import INF, LapTimeModel
from .metrics import format_time, paired_difference
from .models import Condition, RaceScenario
from .montecarlo import GREEN, SC, VSC, RaceState, StartState, sample_race, simulate
from .optimizer import DPOptimizer
from .policies import DPReplanPolicy

STATUS = {"GREEN": GREEN, "VSC": VSC, "SC": SC}


@dataclass
class RaceSituation:
    lap_done: int                      # ostatnie ukończone okrążenie
    compound: str                      # bieżąca mieszanka
    tyre_age: int                      # wiek bieżących opon [okr.] (łącznie z kwalifikacjami)
    set_start_age: int = 0             # wiek kompletu w chwili założenia (0 = nowy)
    used_sets: list = field(default_factory=list)   # wcześniejsze komplety [(mieszanka, wiek startowy)]
    status: str = "GREEN"              # GREEN / VSC / SC na bieżącym okrążeniu
    wet: bool = False


def estimate_deg_multiplier(sc: RaceScenario, compound: str, observations, set_start_age: int = 0,
                            bounds=(0.3, 3.0)) -> tuple[float, float]:
    """Mnożnik degradacji z obserwowanych okrążeń bieżącego stintu.

    observations: [(okrążenie, wiek opony, czas okrążenia [s])], co najmniej 3,
    najlepiej okrążenia bez ruchu i neutralizacji. Model: t = α + m·d(a) + paliwo,
    gdzie d – degradacja z kalibracji; m wyznaczane MNK (odporne na stałą różnicę
    tempa α). Zwraca (m, odchylenie reszt [s]).
    """
    obs = np.asarray(observations, dtype=float)
    if obs.ndim != 2 or len(obs) < 3:
        return 1.0, float("nan")
    m = LapTimeModel(sc)
    c = sc.compound_index(compound)
    laps, ages, times = obs[:, 0].astype(int), obs[:, 1], obs[:, 2]
    x = sc.compounds[c].degradation.delta(ages) * sc.driver.tyre_management
    x = x * (1.0 + m.kappa * (m.N - laps) / m.N)
    y = times - m.fuel[np.clip(laps - 1, 0, m.N - 1)]
    if np.var(x) < 1e-9:
        return 1.0, float("nan")
    mult = float(np.cov(x, y, ddof=0)[0, 1] / np.var(x))
    mult = float(np.clip(mult, *bounds))
    resid = y - (y.mean() - mult * x.mean()) - mult * x
    return mult, float(resid.std(ddof=1))


def scenario_with_multiplier(sc: RaceScenario, mult: float, compounds: list[str] | None = None) -> RaceScenario:
    s = copy.deepcopy(sc)
    if abs(mult - 1.0) > 1e-9:
        for comp in s.compounds:
            if comp.is_slick and (compounds is None or comp.name in compounds):
                comp.degradation = ScaledDegradation(comp.degradation, mult)
    return s


# ----------------------------------------------------------------------
class _OptionPolicy:
    """Opcja strategiczna: wymuszony zjazd na `pit_lap` na typ `pit_type`
    (None – brak zjazdu), potem re-planowanie DP. Przed zjazdem – bez reakcji."""

    def __init__(self, replan: DPReplanPolicy, pit_lap: int | None, pit_type: int | None):
        self.replan, self.pit_lap, self.pit_type = replan, pit_lap, pit_type

    def reset(self):
        self.done = False

    def start_type(self):  # nieużywane w trybie od stanu
        return 0

    def decide(self, s: RaceState):
        if s.condition == Condition.WET or not self.replan.sc.compounds[s.compound].is_slick:
            return self.replan.decide(s)
        if not self.done and self.pit_lap is not None:
            if s.lap == self.pit_lap:
                self.done = True
                return self.pit_type
            return None
        if self.pit_lap is None:
            return None
        return self.replan.decide(s)


class LiveAdvisor:
    def __init__(self, sc: RaceScenario):
        self.sc = sc
        self.opt = DPOptimizer(sc)
        self.N = sc.track.total_laps

    # ------------------------------------------------------------------
    def start_state(self, sit: RaceSituation) -> StartState:
        o = self.opt
        counts = [0] * o.T
        for comp, a0 in sit.used_sets:
            counts[o.type_index(comp, int(a0))] += 1
        t = o.type_index(sit.compound, int(sit.set_start_age))
        counts[t] += 1
        for k, ty in enumerate(o.types):
            if counts[k] > ty.count:
                name = self.sc.compounds[ty.compound].name
                raise ValueError(f"Użyto więcej kompletów {name} (wiek {ty.age}) niż jest w puli ({ty.count})")
        return StartState(int(sit.lap_done), t, float(sit.tyre_age), tuple(counts), len(sit.used_sets),
                          STATUS[sit.status], Condition.WET if sit.wet else Condition.DRY)

    def _pit_loss(self, status: int) -> float:
        tr = self.sc.track
        return tr.pit_loss * (tr.pit_loss_sc_factor if status == SC else
                              tr.pit_loss_vsc_factor if status == VSC else 1.0)

    def deterministic_options(self, st: StartState, horizon: int = 12) -> list[dict]:
        """Opcje z deterministycznym czasem pozostałej części wyścigu (DP od bieżącego stanu)."""
        o, m, N = self.opt, self.opt.m, self.N
        cond = st.condition
        j = o.counts_to_index(st.counts)
        c = o.types[st.set_type].compound
        a0 = int(round(st.age))
        rem = N - st.lap_done
        out = []
        if rem <= 0:
            return out
        name = lambda t: self.sc.compounds[o.types[t].compound].name + (  # noqa: E731
            f" (używ. {o.types[t].age})" if o.types[t].age else "")
        # jedź do mety
        cost = float(m.stint_cost(c, st.lap_done + 1, rem, a0, cond))
        if o.valid[j] and np.isfinite(cost):
            out.append({"opcja": "Jedź do mety", "zjazd": None, "na": None, "typ": None, "det": cost})
        usable = [t for t in range(o.T) if cond == Condition.WET or m.slick[o.types[t].compound]]
        # zjazd teraz na każdy dostępny komplet (stint tym kompletem, dalej optymalnie)
        for t in usable:
            v, _ = o.stint_value(st.lap_done + 1, t, j, cond)
            if not np.isfinite(v):
                continue
            out.append({"opcja": f"Zjazd teraz → {name(t)}", "zjazd": st.lap_done, "na": name(t),
                        "typ": t, "det": self._pit_loss(st.status) + v})
        # zjazd za L okrążeń na najlepszy komplet
        for L in range(1, min(horizon, rem - 1) + 1):
            lap = st.lap_done + L
            run = float(m.stint_cost(c, st.lap_done + 1, L, a0, cond))
            if not np.isfinite(run):
                break
            vals = [(o.stint_value(lap + 1, t, j, cond)[0], t) for t in usable]
            best, bt_ = min(vals) if vals else (INF, None)
            if bt_ is None or not np.isfinite(best):
                continue
            out.append({"opcja": f"Zjazd na okr. {lap} → {name(bt_)}", "zjazd": lap, "na": name(bt_),
                        "typ": bt_, "det": run + self.sc.track.pit_loss + best})
        return out

    def evaluate(self, sit: RaceSituation, horizon: int = 12, n_sims: int = 300, seed: int = 2026,
                 include_policies: bool = True) -> tuple[pd.DataFrame, dict]:
        """Tabela opcji: czas deterministyczny + rozkład MC pozostałej części wyścigu."""
        st = self.start_state(sit)
        opts = self.deterministic_options(st, horizon)
        if not opts:
            return pd.DataFrame(), {}
        replan = DPReplanPolicy(self.sc, self.opt)
        policies = {}
        for op in opts:
            policies[op["opcja"]] = _OptionPolicy(replan, op["zjazd"], op["typ"])
        if include_policies:
            policies["Reaguj na bieżąco (DP re-planowanie)"] = replan
            try:
                from .stochastic import StochasticDPPolicy
                policies["Reaguj na bieżąco (stochastyczne DP)"] = StochasticDPPolicy(self.sc, weather_fallback=replan)
            except Exception:  # noqa: BLE001
                pass
        samples = self._samples(st, n_sims, seed)
        T = {k: np.array([simulate(self.sc, p, s, start=st).total_time for s in samples])
             for k, p in policies.items()}
        det = {op["opcja"]: op["det"] for op in opts}
        M = np.vstack(list(T.values()))
        best = M.min(axis=0)
        ties = np.isclose(M, best[None, :], atol=1e-6)
        win = (ties / ties.sum(axis=0, keepdims=True)).mean(axis=1)
        rows = []
        for k, (name, t) in enumerate(T.items()):
            rows.append({"opcja": name, "czas det. [s]": det.get(name, np.nan),
                         "E[czas] MC [s]": t.mean(), "P5 [s]": np.quantile(t, 0.05),
                         "P95 [s]": np.quantile(t, 0.95), "P(najlepsza)": win[k]})
        df = pd.DataFrame(rows).sort_values("E[czas] MC [s]").reset_index(drop=True)
        df.insert(3, "Δ do najlepszej [s]", df["E[czas] MC [s]"] - df.loc[0, "E[czas] MC [s]"])
        ref = T[df.loc[0, "opcja"]]                 # różnice sparowane (te same scenariusze)
        df["Δ P5 [s]"] = [np.quantile(T[o] - ref, 0.05) for o in df["opcja"]]
        df["Δ P95 [s]"] = [np.quantile(T[o] - ref, 0.95) for o in df["opcja"]]
        df["P(gorsza niż rek.)"] = [float(np.mean(T[o] - ref > 1e-6)) for o in df["opcja"]]
        det_best = min(opts, key=lambda o: o["det"])
        top = df.iloc[0]["opcja"]
        info = {"rekomendacja_MC": top, "rekomendacja_det": det_best["opcja"],
                "pozostało_okr": self.N - st.lap_done,
                "przewaga_nad_drugą_s": float(df["Δ do najlepszej [s]"].iloc[1]) if len(df) > 1 else 0.0,
                "porównanie": paired_difference(T[top], T[df.iloc[1]["opcja"]]) if len(df) > 1 else {}}
        return df, info

    def _samples(self, st: StartState, n: int, seed: int):
        rng = np.random.default_rng(seed)
        ev = self.sc.events
        out = []
        for _ in range(n):
            s = sample_race(self.sc, rng)
            s.track_status[:st.lap_done] = GREEN          # przeszłość nie ma znaczenia
            s.condition[:st.lap_done] = 0
            if st.status in (SC, VSC):                     # trwająca neutralizacja
                rngd = ev.sc_duration if st.status == SC else ev.vsc_duration
                k = int(rng.integers(1, max(rngd[1], 2)))
                s.track_status[st.lap_done:st.lap_done + k] = st.status
            if st.condition == Condition.WET:
                k = int(rng.integers(ev.rain_duration[0], ev.rain_duration[1] + 1))
                s.condition[st.lap_done:st.lap_done + k] = 1
            out.append(s)
        return out
