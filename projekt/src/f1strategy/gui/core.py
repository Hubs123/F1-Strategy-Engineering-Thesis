"""Logika aplikacji GUI (bez zależności od Streamlit – testowalna).

Warstwa prezentacji (``app.py``) wywołuje wyłącznie funkcje z tego modułu:
budowa scenariusza z parametrów, optymalizacja, Monte Carlo, wrażliwość
oraz wykresy matplotlib (te same wykresy trafiają do pracy dyplomowej).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import SCENARIO_DIR, list_scenarios, load_scenario  # noqa: E402
from ..degradation import ScaledDegradation  # noqa: E402
from ..laptime import LapTimeModel  # noqa: E402
from ..metrics import format_time, risk_table  # noqa: E402
from ..models import TYPICAL_RACE_SETS, RaceScenario, Strategy, TyreSet  # noqa: E402
from ..montecarlo import MonteCarloSimulator  # noqa: E402
from ..optimizer import DPOptimizer, enumerate_strategies  # noqa: E402
from ..policies import DPReplanPolicy, FixedPlanPolicy, SafetyCarRulePolicy  # noqa: E402

COLORS = {"SOFT": "#d62728", "MEDIUM": "#f2c200", "HARD": "#bdbdbd",
          "INTERMEDIATE": "#2ca02c", "WET": "#1f77b4"}


# ----------------------------------------------------------------------
# Scenariusz
# ----------------------------------------------------------------------

def available_scenarios() -> list[str]:
    return [s for s in list_scenarios()]


def scenario_from_file(name: str) -> dict:
    return load_scenario(name).to_dict()


def available_events(data_dir: str | Path) -> pd.DataFrame:
    """Lista GP w danych z liczbą suchych edycji (do wyboru w kalibracji)."""
    meta = pd.read_csv(Path(data_dir) / "races_meta.csv")
    g = meta.groupby("Event").agg(lata=("Year", lambda y: sorted(y)),
                                  suche=("Wet", lambda w: int((~w.astype(bool)).sum())),
                                  okrazenia=("TotalLaps", "last"))
    return g.sort_index()


_HIER_CACHE: dict = {}


def hierarchical_model(data_dir: str | Path, years: tuple | None = None):
    """Model dwupoziomowy dopasowany na suchych wyścigach (wszystkie tory, wybrane lata)."""
    key = (str(data_dir), tuple(years) if years else None)
    if key not in _HIER_CACHE:
        from ..data.hierarchical import fit_hierarchical
        from ..validation import dry_laps, load_dataset
        laps, meta = load_dataset(data_dir)
        if years:
            laps = laps[laps["Year"].isin(years)]
        tot = {(int(y), e): int(n) for y, e, n in zip(meta["Year"], meta["Event"], meta["TotalLaps"])}
        _HIER_CACHE[key] = fit_hierarchical(dry_laps(laps, meta), tot)
    return _HIER_CACHE[key]


def scenario_from_data(data_dir: str | Path, event: str, years: list[int] | None = None,
                       use_priors: bool = True, model: str = "hier") -> dict:
    """Kalibracja scenariusza z danych FastF1.

    model="hier" – model dwupoziomowy (globalny profil mieszanek × mnożnik zużycia toru; domyślny),
    model="track" – kalibracja osobna dla toru (+ ściąganie do średniej z torów, gdy use_priors)."""
    from ..data.calibration import build_scenario_joint, neutralisation_probabilities, track_priors
    from ..validation import dry_laps, load_dataset
    laps, meta = load_dataset(data_dir)
    m = meta[meta["Event"] == event]
    if years:
        m = m[m["Year"].isin(years)]
    dry = m[~m["Wet"].astype(bool)]
    tr = laps[(laps["Event"] == event) & laps["Year"].isin(dry["Year"])]
    if tr.empty:
        raise ValueError("Brak suchych wyścigów dla wybranego GP i lat")
    total = {int(y): int(n) for y, n in zip(dry["Year"], dry["TotalLaps"])}
    priors = track_priors(dry_laps(laps, meta), meta) if (use_priors and model != "hier") else None
    probs = neutralisation_probabilities(m) if len(m) >= 2 else {}
    neutral = None
    try:   # neutralizacje z danych (wymaga kolumny 'Neutralizacje' z nowego 'fetch')
        from ..data.calibration import neutralisation_model
        neutral = neutralisation_model(meta, event)
        probs = {"p_safety_car": neutral["p_safety_car"], "p_vsc": neutral["p_vsc"],
                 "p_rain": probs.get("p_rain", 0.05)}
    except (ValueError, KeyError):
        pass
    ev_kw = ({"p_sc": probs["p_safety_car"], "p_vsc": probs["p_vsc"], "p_rain": probs["p_rain"]}
             if probs else {})
    if model == "hier":
        from ..data.hierarchical import build_scenario_hierarchical
        hm = hierarchical_model(data_dir, tuple(sorted(years)) if years else None)
        d = build_scenario_hierarchical(hm, tr, event, event.replace(" Grand Prix", " GP"),
                                        int(m["TotalLaps"].iloc[-1]), float(dry["PitLossMedian"].median()),
                                        **ev_kw)
    else:
        d = build_scenario_joint(tr, event.replace(" Grand Prix", " GP"), total,
                                 int(m["TotalLaps"].iloc[-1]), float(dry["PitLossMedian"].median()),
                                 priors=priors, **ev_kw)
    if neutral:
        d["events"].update(p_sc_lap1=neutral["p_sc_lap1"], sc_duration=list(neutral["sc_duration"]),
                           vsc_duration=list(neutral["vsc_duration"]))
        d["_neutralizacje"] = neutral
    return d


@dataclass
class Params:
    """Parametry edytowalne w GUI (nadpisują wartości scenariusza)."""
    total_laps: int
    pit_loss: float
    p_sc: float
    p_vsc: float
    p_rain: float
    p_sc_lap1: float = 0.10
    deg_scale: float = 1.0
    fuel_effect: float = 0.06
    min_stops: int = 0
    max_stops: int = 3
    max_stint: int | None = None
    tyre_sets: list[dict] | None = field(default_factory=lambda: list(TYPICAL_RACE_SETS))

    @classmethod
    def from_scenario(cls, d: dict) -> "Params":
        r = d.get("regulations", {})
        return cls(total_laps=d["track"]["total_laps"], pit_loss=d["track"]["pit_loss"],
                   p_sc=d.get("events", {}).get("p_safety_car", 0.35),
                   p_vsc=d.get("events", {}).get("p_vsc", 0.3),
                   p_rain=d.get("events", {}).get("p_rain", 0.05),
                   p_sc_lap1=d.get("events", {}).get("p_sc_lap1", 0.10),
                   fuel_effect=d.get("car", {}).get("fuel_effect_per_lap", 0.06),
                   min_stops=r.get("min_pit_stops", 0), max_stops=r.get("max_pit_stops", 3),
                   max_stint=r.get("max_stint_laps"))


def build_scenario(base: dict, p: Params) -> RaceScenario:
    d = copy.deepcopy(base)
    d["track"]["total_laps"] = int(p.total_laps)
    d["track"]["pit_loss"] = float(p.pit_loss)
    d.setdefault("events", {}).update(p_safety_car=p.p_sc, p_vsc=p.p_vsc, p_rain=p.p_rain,
                                      p_sc_lap1=min(p.p_sc_lap1, p.p_sc))
    d.pop("_neutralizacje", None)
    d.pop("_mnoznik_zuzycia", None)
    d.setdefault("car", {})["fuel_effect_per_lap"] = float(p.fuel_effect)
    d.setdefault("regulations", {}).update(min_pit_stops=int(p.min_stops),
                                           max_pit_stops=int(p.max_stops),
                                           max_stint_laps=int(p.max_stint) if p.max_stint else None)
    have = {c["name"] for c in d["compounds"]}
    d["tyre_sets"] = ([t for t in p.tyre_sets if t["compound"] in have and int(t["count"]) > 0]
                      if p.tyre_sets else None)
    sc = RaceScenario.from_dict(d)
    if p.deg_scale != 1.0:
        for c in sc.compounds:
            c.degradation = ScaledDegradation(c.degradation, p.deg_scale)
    return sc


# ----------------------------------------------------------------------
# Obliczenia
# ----------------------------------------------------------------------

@dataclass
class Analysis:
    best: Strategy
    ranking: list[Strategy]
    t_dp: float
    t_rank: float


def analyse(sc: RaceScenario) -> Analysis:
    t0 = time.perf_counter()
    best = DPOptimizer(sc).solve()
    t1 = time.perf_counter()
    ranking = enumerate_strategies(sc)
    t2 = time.perf_counter()
    return Analysis(best, ranking, t1 - t0, t2 - t1)


def ranking_table(an: Analysis, top: int = 15) -> pd.DataFrame:
    b = an.best.expected_time
    rows = []
    for s in an.ranking[:top]:
        rows.append({"strategia": s.label(), "postoje": s.n_stops,
                     "mieszanki": " → ".join(st.compound + (f" (używ. {st.start_age})" if st.start_age else "")
                                             for st in s.stints),
                     "okrążenia zjazdów": ", ".join(map(str, s.pit_laps)) or "–",
                     "czas": format_time(s.expected_time), "strata [s]": round(s.expected_time - b, 2)})
    return pd.DataFrame(rows)


def candidate_strategies(an: Analysis, n: int) -> list[Strategy]:
    """Najlepszy wariant każdego z n najlepszych typów strategii."""
    out, kinds = [], set()
    for s in an.ranking:
        k = (s.n_stops, tuple(st.compound for st in s.stints))
        if k in kinds:
            continue
        kinds.add(k)
        out.append(s)
        if len(out) >= n:
            break
    return out


def stochastic_analysis(sc: RaceScenario):
    """Stochastyczne DP z łańcuchem Markowa SC/VSC: plan nominalny, E[T], okno zjazdu pod SC."""
    from ..stochastic import StochasticDPOptimizer, sc_pit_window
    opt = StochasticDPOptimizer(sc)
    return opt, pd.DataFrame(sc_pit_window(opt))


def run_monte_carlo(sc: RaceScenario, an: Analysis, n_candidates: int = 3, n_sims: int = 1000,
                    seed: int = 2026, sc_rule: bool = True, stochastic_opt=None):
    t0 = time.perf_counter()
    mc = MonteCarloSimulator(sc, n_sims=n_sims, seed=seed)
    replan = DPReplanPolicy(sc)
    policies = {"DP re-planowanie (pętla zamknięta)": replan}
    if stochastic_opt is not None:
        from ..stochastic import StochasticDPPolicy
        policies["Stochastyczne DP (SC/VSC)"] = StochasticDPPolicy(sc, stochastic_opt, replan)
    for s in candidate_strategies(an, n_candidates):
        policies[f"Plan {s.label()}"] = FixedPlanPolicy(sc, s, replan)
        if sc_rule:
            policies[f"Plan+SC {s.label()}"] = SafetyCarRulePolicy(sc, s, 6, replan)
    res = mc.compare(policies)
    return res, risk_table(res), time.perf_counter() - t0


def fig_sc_window(win: pd.DataFrame, total_laps: int):
    """Pasek planu nominalnego z zaznaczonymi okrążeniami, na których warto zjechać pod SC/VSC."""
    fig, ax = plt.subplots(figsize=(9, 2.3))
    for _, g in win.groupby("stint"):
        c = g["mieszanka"].iloc[0].split(" ")[0]
        ax.barh(0, len(g) + (1 if g["okr."].iloc[-1] == total_laps - 1 else 0), left=g["okr."].iloc[0] - 1,
                height=0.5, color=COLORS.get(c, "#999"), ec="k", lw=0.6)
    sc_l = win.loc[win["zjazd pod SC"] != "", "okr."]
    vsc_l = win.loc[win["zjazd pod VSC"] != "", "okr."]
    ax.scatter(sc_l - 0.5, np.full(len(sc_l), 1.0), marker="s", color="#d62728", s=22)
    ax.scatter(vsc_l - 0.5, np.full(len(vsc_l), 0.6), marker="s", color="#ff7f0e", s=22)
    ax.set_yticks([0, 0.6, 1.0], ["plan", "zjazd pod VSC", "zjazd pod SC"], fontsize=8)
    ax.set_ylim(-0.4, 1.3)
    ax.set_xlim(0, total_laps)
    ax.set_xlabel("Okrążenie")
    ax.set_title("Plan nominalny i okno zjazdu pod neutralizacją (stochastyczne DP)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def sensitivity(sc: RaceScenario, param: str, rel: float = 0.3, n: int = 9) -> pd.DataFrame:
    base = {"pit_loss": sc.track.pit_loss, "deg_scale": 1.0,
            "fuel_effect": sc.car.fuel_effect_per_lap}[param]
    rows = []
    for v in base * np.linspace(1 - rel, 1 + rel, n):
        s = copy.deepcopy(sc)
        if param == "pit_loss":
            s.track.pit_loss = float(v)
        elif param == "deg_scale":
            for c in s.compounds:
                c.degradation = ScaledDegradation(c.degradation, float(v))
        else:
            s.car.fuel_effect_per_lap = float(v)
        st = DPOptimizer(s).solve()
        rows.append({"wartość": round(float(v), 4), "strategia": st.label(),
                     "typ": st.label().split(" [")[0], "postoje": st.n_stops,
                     "czas [s]": st.expected_time})
    return pd.DataFrame(rows)


def recommendation_summary(sc: RaceScenario, an: Analysis, risk: pd.DataFrame | None = None) -> dict:
    b = an.best
    out = {"strategia": b.label(), "czas": format_time(b.expected_time), "postoje": b.n_stops,
           "stinty": [{"mieszanka": s.compound, "używana": bool(s.start_age), "od": s.start_lap,
                       "do": s.end_lap, "okrążeń": s.length} for s in b.stints],
           "czas_obliczeń_s": an.t_dp + an.t_rank}
    if risk is not None and len(risk):
        top = risk.iloc[0]
        out["najlepsza_w_MC"] = top["strategia"]
        out["P95_s"] = float(top["P95 [s]"])
    return out


# ----------------------------------------------------------------------
# Wykresy
# ----------------------------------------------------------------------

def fig_strategies(strategies: list[Strategy], total_laps: int, best_time: float | None = None,
                   title: str = "Strategie"):
    n = len(strategies)
    fig, ax = plt.subplots(figsize=(8, 0.42 * n + 1.2))
    best_time = best_time if best_time is not None else min(s.expected_time for s in strategies)
    for y, s in enumerate(strategies):
        for st in s.stints:
            ax.barh(y, st.length, left=st.start_lap - 1, color=COLORS.get(st.compound, "#999"),
                    edgecolor="k", lw=0.6, hatch="//" if st.start_age else None)
        ax.text(total_laps + 0.8, y, f"+{s.expected_time - best_time:.1f} s", va="center", fontsize=9)
    ax.set_yticks(range(n), [s.label().split(" [")[0] for s in strategies])
    ax.invert_yaxis()
    ax.set_xlim(0, total_laps + 9)
    ax.set_xlabel("Okrążenie")
    ax.set_title(title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c], ec="k") for c in ("SOFT", "MEDIUM", "HARD")]
    handles.append(plt.Rectangle((0, 0), 1, 1, fc="white", ec="k", hatch="//"))
    ax.legend(handles, ["SOFT", "MEDIUM", "HARD", "komplet używany"], loc="upper center",
              bbox_to_anchor=(0.5, -0.12 - 0.6 / max(n, 1)), ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def fig_degradation(sc: RaceScenario, max_age: int = 40):
    m = LapTimeModel(sc)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, c in enumerate(sc.compounds):
        if not c.is_slick:
            continue
        lim = min(int(m.max_laps[i]), max_age)
        a = np.arange(lim)
        ax.plot(a, c.pace_offset + m.delta[i, :lim], color=COLORS.get(c.name), lw=2.2,
                label=f"{c.name} (limit {lim} okr.)")
    ax.set_xlabel("Wiek opony [okr.]")
    ax.set_ylabel("Strata względem nowej HARD [s/okr.]")
    ax.set_title("Model tempa i degradacji mieszanek")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_mc(results: dict, reference: str | None = None, bins: int = 50):
    names = list(results)
    reference = reference or names[0]
    ref = results[reference].times
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for n in names:
        axes[0].hist(results[n].times / 60, bins=bins, histtype="step", lw=1.5, label=n)
    axes[0].set_xlabel("Czas wyścigu [min]")
    axes[0].set_ylabel("Liczba symulacji")
    axes[0].set_title("Rozkład czasu wyścigu")
    diffs = [results[n].times - ref for n in names if n != reference]
    labels = [n for n in names if n != reference]
    if diffs:
        axes[1].boxplot(diffs, vert=False, showfliers=False)
        axes[1].set_yticks(range(1, len(labels) + 1), labels, fontsize=8)
        axes[1].axvline(0, color="k", lw=1)
    axes[1].set_xlabel(f"Różnica względem: {reference} [s]")
    axes[1].set_title("Różnice (wspólne liczby losowe)")
    axes[0].legend(fontsize=7)
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_sensitivity(df: pd.DataFrame, param_label: str):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    kinds = list(dict.fromkeys(df["typ"]))
    cmap = plt.get_cmap("tab10")
    for k_i, k in enumerate(kinds):
        d = df[df["typ"] == k]
        ax.scatter(d["wartość"], d["czas [s]"] / 60, color=cmap(k_i), s=40, label=k, zorder=3)
    ax.plot(df["wartość"], df["czas [s]"] / 60, color="#888", lw=1, zorder=2)
    ax.set_xlabel(param_label)
    ax.set_ylabel("Czas optymalnej strategii [min]")
    ax.set_title("Wrażliwość rekomendacji")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Pojedynek z rywalem / undercut
# ----------------------------------------------------------------------

def run_duel(sc: RaceScenario, ours: Strategy, rival: Strategy, params, n_sims: int = 500,
             seed: int = 2026):
    from ..duel import DuelSimulator
    sim = DuelSimulator(sc, n_sims, seed)
    df = sim.run(ours, rival, params)
    return df, sim.summary(df)


def run_undercut_window(sc: RaceScenario, rival: Strategy, params, shifts=range(-6, 7),
                        n_sims: int = 300, seed: int = 2026, with_cover: bool = True) -> pd.DataFrame:
    from dataclasses import replace
    from ..duel import undercut_window
    a = undercut_window(sc, rival, replace(params, rival_cover=False), shifts, n_sims, seed)
    a = a.rename(columns={"P(przed rywalem)": "P – rywal bez reakcji",
                          "średnia różnica [s]": "różnica – bez reakcji [s]"})
    if with_cover:
        b = undercut_window(sc, rival, replace(params, rival_cover=True), shifts, n_sims, seed)
        a["P – rywal kontruje"] = b["P(przed rywalem)"].values
        a["różnica – kontra [s]"] = b["średnia różnica [s]"].values
    return a


def fig_undercut(df: pd.DataFrame, rival_lap: int):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = df["przesunięcie [okr.]"]
    ax.plot(x, 100 * df["P – rywal bez reakcji"], "o-", lw=2, label="rywal bez reakcji")
    if "P – rywal kontruje" in df:
        ax.plot(x, 100 * df["P – rywal kontruje"], "s--", lw=2, label="rywal kontruje")
    ax.axvline(0, color="k", lw=1)
    ax.text(-0.2, ax.get_ylim()[1] * 0.95, "← undercut", ha="right", va="top", fontsize=9)
    ax.text(0.2, ax.get_ylim()[1] * 0.95, "overcut →", ha="left", va="top", fontsize=9)
    ax.set_xlabel(f"Przesunięcie naszego 1. zjazdu względem rywala (rywal: okr. {rival_lap}) [okr.]")
    ax.set_ylabel("P(ukończenia przed rywalem) [%]")
    ax.set_title("Okno undercutu / overcutu")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_duel(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.hist(df["różnica [s]"].clip(-30, 30), bins=50, color="#4c72b0", alpha=0.8)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Przewaga nad rywalem na mecie [s] (> 0: przed rywalem)")
    ax.set_ylabel("Liczba symulacji")
    ax.set_title("Pojedynek z rywalem")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Przed wyścigiem: scenariusze "co jeśli"
# ----------------------------------------------------------------------

def run_whatif(sc: RaceScenario, events: pd.DataFrame) -> pd.DataFrame:
    from ..whatif import Event, evaluate_scenario
    evs = [Event(str(r["rodzaj"]), int(r["od okrążenia"]), int(r["liczba okrążeń"]))
           for _, r in events.dropna().iterrows() if int(r["liczba okrążeń"]) > 0]
    return evaluate_scenario(sc, evs)


def run_sc_sweep(sc: RaceScenario, kind: str = "SC", laps: int = 4) -> pd.DataFrame:
    from ..whatif import sc_timing_sweep
    return sc_timing_sweep(sc, kind, laps)


def fig_sc_sweep(df: pd.DataFrame, kind: str, plan: Strategy):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    styles = {"Plan sztywny": ("#7f7f7f", "-"), "DP z re-planowaniem": ("#1f77b4", "-"),
              "Stochastyczne DP": ("#ff7f0e", "--"), "Optimum z wiedzą z góry": ("#2ca02c", ":")}
    for n, (col, ls) in styles.items():
        ax.plot(df["okr. wyjazdu"], df[n], ls, color=col, lw=2, label=n)
    for p in plan.pit_laps:
        ax.axvline(p, color="k", lw=0.8, alpha=0.5)
        ax.text(p, ax.get_ylim()[1], f" zjazd w planie ({p})", fontsize=7, va="top", rotation=90)
    ax.set_xlabel(f"Okrążenie wyjazdu {kind}")
    ax.set_ylabel("Strata względem wyścigu bez neutralizacji [s]")
    ax.set_title(f"Wpływ momentu wyjazdu {kind} na czas wyścigu")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# W trakcie wyścigu: ocena opcji od bieżącego stanu
# ----------------------------------------------------------------------

def parse_observed_laps(text: str):
    """Linie 'okrążenie;wiek_opony;czas' (czas w s lub m:ss.sss) -> lista krotek."""
    out = []
    for line in (text or "").strip().splitlines():
        parts = [p.strip() for p in line.replace(",", ".").replace("\t", ";").split(";") if p.strip()]
        if len(parts) != 3:
            continue
        t = parts[2]
        if ":" in t:
            mm, ss = t.split(":")
            t = 60 * float(mm) + float(ss)
        out.append((int(float(parts[0])), float(parts[1]), float(t)))
    return out


def live_evaluate(sc: RaceScenario, situation, observed_text: str = "", apply_mult: bool = True,
                  horizon: int = 10, n_sims: int = 300, seed: int = 2026):
    from ..live import LiveAdvisor, estimate_deg_multiplier, scenario_with_multiplier
    obs = parse_observed_laps(observed_text)
    mult, resid = (1.0, float("nan"))
    if len(obs) >= 3:
        mult, resid = estimate_deg_multiplier(sc, situation.compound, obs, situation.set_start_age)
    sc2 = scenario_with_multiplier(sc, mult) if apply_mult else sc
    df, info = LiveAdvisor(sc2).evaluate(situation, horizon, n_sims, seed)
    info.update(mnożnik=mult, sigma_reszt=resid, n_obs=len(obs))
    return df, info


def fig_live_options(df: pd.DataFrame, top: int = 12):
    """Różnica czasu każdej opcji względem rekomendowanej – w tych samych scenariuszach losowych."""
    d = df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(d) + 1.3))
    y = np.arange(len(d))
    ax.hlines(y, d["Δ P5 [s]"], d["Δ P95 [s]"], color="#bbb", lw=5, label="P5–P95 różnicy")
    ax.plot(d["Δ do najlepszej [s]"], y, "o", color="#1f77b4", label="średnia różnica")
    ax.set_yticks(y, d["opcja"], fontsize=8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"Strata względem rekomendacji ({df.iloc[0]['opcja']}) w tym samym scenariuszu [s]")
    ax.set_title("Opcje strategiczne od bieżącego stanu (Monte Carlo, wspólne liczby losowe)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig
