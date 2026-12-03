"""Interfejs wiersza poleceń.

    python -m f1strategy demo --scenario monza --sims 2000
    python -m f1strategy optimize --scenario bahrain --top 10
    python -m f1strategy fetch --years 2023 2024 2025 --event "Italian Grand Prix"
    python -m f1strategy calibrate --laps data_out/laps_*_Italian_Grand_Prix.csv \
        --meta data_out/races_meta.csv --race-laps 53 --track "Monza" --out scenarios/monza_kalibracja.json
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from .config import list_scenarios, load_scenario
from .metrics import format_time, risk_table
from .montecarlo import MonteCarloSimulator
from .optimizer import DPOptimizer, enumerate_strategies
from .policies import DPReplanPolicy, FixedPlanPolicy, SafetyCarRulePolicy


def cmd_optimize(a):
    sc = load_scenario(a.scenario)
    t0 = time.perf_counter()
    best = DPOptimizer(sc).solve()
    t1 = time.perf_counter()
    cands = enumerate_strategies(sc)
    t2 = time.perf_counter()
    print(f"\n=== {sc.track.name}: {sc.track.total_laps} okr., pit loss {sc.track.pit_loss:.1f}s ===")
    print(f"Optimum DP: {best.label()}  ->  {format_time(best.expected_time)}  ({(t1-t0)*1e3:.0f} ms)")
    for i, s in enumerate(best.stints, 1):
        print(f"   stint {i}: {s.compound:<7} okr. {s.start_lap:>2}-{s.end_lap:<2} ({s.length} okr.)")
    print(f"\nRanking typów strategii ({len(cands)} wariantów, {(t2-t1)*1e3:.0f} ms):")
    for s in cands[:a.top]:
        print(f"  {s.label():<32} {format_time(s.expected_time)}  (+{s.expected_time-best.expected_time:6.2f}s)")
    return sc, best, cands


def cmd_demo(a):
    sc, best, cands = cmd_optimize(a)
    t0 = time.perf_counter()
    mc = MonteCarloSimulator(sc, n_sims=a.sims, seed=a.seed)
    from .stochastic import StochasticDPPolicy
    fallback = DPReplanPolicy(sc)
    policies = {"DP re-planowanie": fallback, "Stochastyczne DP (SC/VSC)": StochasticDPPolicy(sc, weather_fallback=fallback)}
    seen = set()
    for s in cands:
        kind = s.label().split(" [")[0]
        if kind in seen:
            continue
        seen.add(kind)
        policies[f"Plan {s.label()}"] = FixedPlanPolicy(sc, s, fallback)
        policies[f"Plan+SC {s.label()}"] = SafetyCarRulePolicy(sc, s, 6, fallback)
        if len(seen) >= a.candidates:
            break
    res = mc.compare(policies)
    t1 = time.perf_counter()
    df = risk_table(res)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    cols = ["strategia", "średnia [s]", "Δ do najlepszej [s]", "odch. std [s]", "P95 [s]",
            "CVaR95 [s]", "P(najlepsza)", "śr. żal [s]", "śr. l. postojów"]
    print(f"\nMonte Carlo: {a.sims} symulacji x {len(policies)} polityk ({t1-t0:.1f} s)")
    print(df[cols].round(2).to_string(index=False))


def cmd_fetch(a):
    from .data.fastf1_loader import collect_season_data, configure
    configure(a.cache, a.offline)
    collect_season_data(a.years, a.event or None, a.out)


def cmd_calibrate(a):
    from .data import calibration as cal
    laps = pd.concat([pd.read_csv(p) for p in a.laps])
    if "Year" in laps:   # stinty z różnych lat muszą mieć różne identyfikatory
        laps["StintId"] = laps["Year"].astype(str) + "_" + laps["StintId"].astype(str)
    total = a.total_laps
    pit = a.pit_loss
    meta = None
    if a.meta:
        meta = pd.read_csv(a.meta)
        total = dict(zip(meta["Year"], meta["TotalLaps"]))
        if pit is None:
            pit = float(meta["PitLossMedian"].median())
    if pit is None:
        raise SystemExit("Podaj --pit-loss albo --meta races_meta.csv")
    probs = cal.neutralisation_probabilities(meta) if meta is not None and len(meta) >= 3 else {}
    if a.method == "joint":
        quad = a.quadratic
        priors = None
        if a.priors_from:
            from .validation import dry_laps, load_dataset
            all_laps, all_meta = load_dataset(a.priors_from)
            priors = cal.track_priors(dry_laps(all_laps, all_meta), all_meta, quadratic=quad)
        res = cal.joint_calibration(laps, total, quad)
        if priors:
            res = cal.shrink(res, priors)
        g, ge = res["fuel_effect"]
        print(f"Kalibracja łączna: {res['n_laps']} okr., {res['n_groups']} par kierowca×wyścig")
        print(f"Efekt paliwa: {g:.4f} ± {ge:.4f} s/okr.   tempo bazowe: {res['base_lap_time']:.3f} s"
              f"   sigma reszt: {res['residual_std']:.3f} s")
        print(cal.joint_table(res).round(4).to_string(index=False))
        d = cal.build_scenario_joint(laps, a.track, total, a.race_laps, pit, quad, priors=priors,
                                     **({"p_sc": probs["p_safety_car"], "p_vsc": probs["p_vsc"],
                                         "p_rain": probs["p_rain"]} if probs else {}))
    else:
        n = a.race_laps
        laps["FuelCorrected"] = laps["LapTimeSeconds"] - a.fuel_effect * (
            (laps["Year"].map(total) if isinstance(total, dict) else total) - laps["LapNumber"])
        print(cal.comparison_table(cal.fit_compound_models(laps)).round(3).to_string(index=False))
        d = cal.build_scenario_dict(laps, a.track, n, pit, fuel_effect=a.fuel_effect)
    if probs:
        print(f"Neutralizacje (z {len(meta)} wyścigów): P(SC)={probs['p_safety_car']:.2f}, "
              f"P(VSC)={probs['p_vsc']:.2f}, P(deszcz)={probs['p_rain']:.2f}")
    print(f"Strata na pit stop: {pit:.2f} s")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    print(f"Zapisano scenariusz: {a.out}")


def cmd_validate(a):
    from pathlib import Path
    from .validation import summary, validate_all
    from .models import TYPICAL_RACE_SETS
    df = validate_all(a.data, a.test_year, a.min_train, not a.no_priors, not a.no_overrides,
                      a.quadratic, TYPICAL_RACE_SETS if a.tyre_pool == "typowa" else None,
                      model=a.model)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = ["GP", "lata_kalibracji", "SC_w_teście", "rekomendacja", "typ_stawki", "typ_zwycięzcy",
            "udział_stawki_z_typem_rek", "błąd_1_zjazdu", "błąd_czasu_%"]
    print(df[cols].round(2).to_string(index=False))
    print()
    print(summary(df).to_string())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_{a.tag}" if a.tag else ""
    df.to_csv(out / f"walidacja_{a.test_year}{tag}.csv", index=False)
    summary(df).to_csv(out / f"walidacja_{a.test_year}{tag}_podsumowanie.csv")
    print(f"\nZapisano wyniki w {out}/")


def cmd_gui(a):
    import subprocess
    import sys
    from pathlib import Path
    app = Path(__file__).resolve().parent / "gui" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], check=False)


def main(argv=None):
    p = argparse.ArgumentParser(prog="f1strategy", description="System wspomagania decyzji – strategie pit stopów F1")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("optimize", cmd_optimize), ("demo", cmd_demo)):
        q = sub.add_parser(name)
        q.add_argument("--scenario", default="monza", help=f"dostępne: {', '.join(list_scenarios())} lub ścieżka .json")
        q.add_argument("--top", type=int, default=10)
        q.add_argument("--sims", type=int, default=1000)
        q.add_argument("--seed", type=int, default=2026)
        q.add_argument("--candidates", type=int, default=3)
        q.set_defaults(fn=fn)
    q = sub.add_parser("fetch")
    q.add_argument("--years", type=int, nargs="+", required=True)
    q.add_argument("--event", nargs="*")
    q.add_argument("--out", default="data_out")
    q.add_argument("--cache", help="katalog cache FastF1 (np. ../stare_skrypty/cache)")
    q.add_argument("--offline", action="store_true", help="tylko dane z cache, bez logowania do F1TV")
    q.set_defaults(fn=cmd_fetch)
    q = sub.add_parser("calibrate")
    q.add_argument("--laps", nargs="+", required=True)
    q.add_argument("--track", required=True)
    q.add_argument("--meta", help="races_meta.csv z polecenia fetch (liczba okrążeń, pit loss, SC)")
    q.add_argument("--race-laps", type=int, required=True, help="liczba okrążeń wyścigu docelowego")
    q.add_argument("--total-laps", type=int, help="liczba okrążeń w danych (gdy brak --meta)")
    q.add_argument("--pit-loss", type=float, help="strata na pit stop [s] (domyślnie mediana z --meta)")
    q.add_argument("--out", required=True)
    q.add_argument("--method", choices=["joint", "stint"], default="joint",
                   help="joint: efekty stałe kierowca×wyścig (domyślnie); stint: per mieszanka")
    q.add_argument("--quadratic", action="store_true",
                   help="kwadratowy model degradacji (domyślnie liniowy – wybrany na walidacji 2024)")
    q.add_argument("--priors-from", help="katalog z danymi wszystkich torów (np. data_out) – "
                                         "ściąganie oszacowań w stronę średniej z torów")
    q.add_argument("--fuel-effect", type=float, default=0.06, help="efekt paliwa dla metody stint")
    q.set_defaults(fn=cmd_calibrate)
    q = sub.add_parser("validate", help="kalibracja na latach < rok testowy, test na roku testowym")
    q.add_argument("--data", default="data_out")
    q.add_argument("--test-year", type=int, default=2025)
    q.add_argument("--min-train", type=int, default=2, help="min. liczba suchych edycji do kalibracji")
    q.add_argument("--out", default="wyniki")
    q.add_argument("--no-priors", action="store_true", help="bez ściągania w stronę średniej z torów")
    q.add_argument("--no-overrides", action="store_true", help="bez przepisów specyficznych dla wyścigu")
    q.add_argument("--quadratic", action="store_true",
                   help="kwadratowy model degradacji (domyślnie liniowy – wybrany na walidacji 2024)")
    q.add_argument("--model", choices=["hier", "track"], default="hier",
                   help="hier: model dwupoziomowy (domyślny); track: kalibracja osobna dla toru")
    q.add_argument("--tyre-pool", choices=["typowa", "brak"], default="typowa",
                   help="pula kompletów opon na wyścig (typowa: używane SOFT po kwalifikacjach)")
    q.add_argument("--tag", default="", help="przyrostek nazwy plików wyników")
    q.set_defaults(fn=cmd_validate)
    q = sub.add_parser("gui", help="uruchamia aplikację graficzną (Streamlit)")
    q.set_defaults(fn=cmd_gui)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
