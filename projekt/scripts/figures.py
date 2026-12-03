"""Generuje rysunki do pracy (PDF, gotowe do \\includegraphics).

    python scripts/figures.py --scenario monza --out ../praca/Figures
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1strategy import DPOptimizer, LapTimeModel, MonteCarloSimulator, enumerate_strategies, load_scenario  # noqa: E402
from f1strategy.policies import DPReplanPolicy, FixedPlanPolicy  # noqa: E402

COLORS = {"SOFT": "#d62728", "MEDIUM": "#e6b800", "HARD": "#555555", "INTERMEDIATE": "#2ca02c"}
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})


def fig_degradation(sc, out):
    m = LapTimeModel(sc)
    ages = np.arange(45)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, c in enumerate(sc.compounds):
        if not c.is_slick:
            continue
        ax.plot(ages, c.pace_offset + m.delta[i, :45], color=COLORS[c.name], lw=2, label=c.name)
    ax.set_xlabel("Wiek opony [okr.]")
    ax.set_ylabel("Strata względem nowej opony HARD [s]")
    ax.set_title(f"Model degradacji ogumienia – {sc.track.name}")
    ax.set_ylim(-1.2, 4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "degradacja_modele.pdf")


def fig_strategy_ranking(sc, out, top=12):
    cands = enumerate_strategies(sc)[:top]
    best = cands[0].expected_time
    fig, ax = plt.subplots(figsize=(7, 0.35 * top + 1))
    for y, s in enumerate(cands):
        for st in s.stints:
            ax.barh(y, st.length, left=st.start_lap - 1, color=COLORS[st.compound], edgecolor="k", lw=0.5)
        ax.text(sc.track.total_laps + 1, y, f"+{s.expected_time - best:.1f} s", va="center", fontsize=9)
    ax.set_yticks(range(len(cands)), [s.label().split(" [")[0] for s in cands])
    ax.invert_yaxis()
    ax.set_xlim(0, sc.track.total_laps + 8)
    ax.set_xlabel("Okrążenie")
    ax.set_title("Najlepsze warianty strategii (DP, model deterministyczny)")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out / "ranking_strategii.pdf")


def fig_mc_hist(sc, out, n=1000):
    mc = MonteCarloSimulator(sc, n_sims=n, seed=2026)
    cands = enumerate_strategies(sc)
    plans = {"DP re-planowanie": DPReplanPolicy(sc)}
    kinds = []
    for s in cands:
        k = s.label().split(" [")[0]
        if k not in kinds:
            kinds.append(k)
            plans[s.label()] = FixedPlanPolicy(sc, s)
        if len(kinds) == 2:
            break
    res = mc.compare(plans)
    ref = res["DP re-planowanie"].times
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, r in res.items():
        if name == "DP re-planowanie":
            continue
        ax.hist(r.times - ref, bins=60, alpha=0.6, label=name)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Różnica czasu względem polityki DP re-planowania [s]")
    ax.set_ylabel("Liczba symulacji")
    ax.set_title(f"Monte Carlo ({n} wyścigów, wspólne liczby losowe)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "mc_roznice.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="monza")
    p.add_argument("--out", default="figures_out")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc = load_scenario(a.scenario)
    fig_degradation(sc, out)
    fig_strategy_ranking(sc, out)
    fig_mc_hist(sc, out)
    print(f"Zapisano rysunki w {out.resolve()}")
