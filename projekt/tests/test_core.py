import itertools

import numpy as np
import pandas as pd
import pytest

from f1strategy import (Condition, DPOptimizer, LapTimeModel, MonteCarloSimulator, Stint,
                        Strategy, enumerate_strategies, load_scenario)
from f1strategy.data.calibration import build_scenario_dict, fit_compound_models
from f1strategy.degradation import (CliffDegradation, LinearDegradation, QuadraticDegradation,
                                    fit_all, fit_cliff, fit_linear, fit_quadratic)
from f1strategy.metrics import risk_table
from f1strategy.montecarlo import RaceSample, simulate
from f1strategy.policies import DPReplanPolicy, FixedPlanPolicy, SafetyCarRulePolicy
from f1strategy.sensitivity import robustness, sweep


@pytest.fixture(scope="module")
def monza():
    return load_scenario("monza")


@pytest.fixture(scope="module")
def bahrain():
    return load_scenario("bahrain")


@pytest.fixture(scope="module")
def short_race(monza):
    sc = load_scenario("monza")
    sc.track.total_laps = 14
    return sc


# ---------------------------------------------------------------- degradacja
def test_degradation_zero_at_new_tyre():
    for m in (LinearDegradation(0.05), QuadraticDegradation(0.03, 0.001), CliffDegradation(0.04, 10, 0.02)):
        assert m.delta(0) == pytest.approx(0.0)
        assert m.delta(20) > m.delta(5)


def _synthetic(model, n_stints=30, laps=25, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    age, y, g = [], [], []
    for j in range(n_stints):
        alpha = 80 + rng.normal(0, 0.8)
        a = np.arange(rng.integers(laps // 2, laps))
        age.append(a)
        y.append(alpha + model.delta(a) + rng.normal(0, noise, len(a)))
        g.append(np.full(len(a), j))
    return np.concatenate(age), np.concatenate(y), np.concatenate(g)


def test_fit_recovers_linear_rate():
    age, y, g = _synthetic(LinearDegradation(0.07))
    assert fit_linear(age, y, g).model.rate == pytest.approx(0.07, abs=0.01)


def test_fit_recovers_cliff_and_selects_nonlinear():
    true = CliffDegradation(0.04, 12, 0.03)
    age, y, g = _synthetic(true, laps=30)
    r = fit_cliff(age, y, g)
    assert abs(r.model.cliff_age - 12) <= 2
    best, allr = fit_all(age, y, g, "bic")
    assert best.model.kind in ("cliff", "quadratic", "exponential")
    assert allr["linear"].bic > best.bic


# ---------------------------------------------------------------- model czasu
def test_stint_cost_matches_lap_sum(monza):
    m = LapTimeModel(monza)
    for c, start, L, a0 in [(0, 1, 10, 0), (1, 5, 20, 3), (2, 30, 24, 0)]:
        direct = sum(m.lap_time(start + k, c, a0 + k) for k in range(L))
        assert float(m.stint_cost(c, start, L, a0)) == pytest.approx(direct, rel=1e-12)


# ---------------------------------------------------------------- DP
def brute_force(sc, max_stops=2):
    """Pełny przegląd wszystkich strategii (mały wyścig) – wzorzec dla DP."""
    m = LapTimeModel(sc)
    N, best = sc.track.total_laps, None
    slicks = [i for i, c in enumerate(sc.compounds) if c.is_slick]
    for n in range(1, max_stops + 1):
        for pits in itertools.combinations(range(1, N), n):
            bounds = (0,) + pits + (N,)
            for seq in itertools.product(slicks, repeat=n + 1):
                if len({sc.compounds[c].name for c in seq}) < 2:
                    continue
                st = Strategy([Stint(sc.compounds[c].name, bounds[k] + 1, bounds[k + 1])
                               for k, c in enumerate(seq)])
                t = m.strategy_time(st)
                if best is None or t < best[0]:
                    best = (t, st)
    return best


def test_dp_equals_brute_force(short_race):
    short_race.regulations.max_pit_stops = 2
    t_bf, _ = brute_force(short_race, 2)
    st = DPOptimizer(short_race).solve()
    assert st.expected_time == pytest.approx(t_bf, rel=1e-12)


def test_dp_matches_sequence_enumeration(monza):
    dp = DPOptimizer(monza).solve()
    cands = enumerate_strategies(monza)
    assert cands[0].expected_time == pytest.approx(dp.expected_time, rel=1e-12)


def test_dp_strategy_is_legal_and_consistent(monza):
    st = DPOptimizer(monza).solve()
    assert len(set(st.compounds)) >= 2
    assert st.stints[0].start_lap == 1 and st.stints[-1].end_lap == monza.track.total_laps
    for a, b in zip(st.stints, st.stints[1:]):
        assert b.start_lap == a.end_lap + 1
    assert LapTimeModel(monza).strategy_time(st) == pytest.approx(st.expected_time, rel=1e-12)


def test_replan_follows_plan_on_green(monza):
    opt = DPOptimizer(monza)
    plan = opt.solve()
    t = opt.type_index(plan.stints[0].compound)
    counts = [0] * opt.T
    counts[t] = 1
    pit_lap = plan.pit_laps[0]
    for lap in range(1, pit_lap + 1):
        d = opt.replan(lap, t, lap, counts, monza.track.pit_loss)
        assert d.pit_now == (lap == pit_lap)


def test_replan_pits_under_safety_car_near_window(monza):
    opt = DPOptimizer(monza)
    plan = opt.solve()
    t = opt.type_index(plan.stints[0].compound)
    counts = [0] * opt.T
    counts[t] = 1
    lap = plan.pit_laps[0] - 4
    d = opt.replan(lap, t, lap, counts, monza.track.pit_loss * monza.track.pit_loss_sc_factor)
    assert d.pit_now


def test_rain_switch_to_intermediates(monza):
    opt = DPOptimizer(monza)
    t = opt.type_index("MEDIUM")
    counts = [0] * opt.T
    counts[t] = 1
    d = opt.replan(20, t, 20, counts, monza.track.pit_loss, Condition.WET)
    nxt = monza.compounds[opt.types[d.next_type].compound].name
    assert d.pit_now and nxt == "INTERMEDIATE"


# ---------------------------------------------------------------- Monte Carlo
def _quiet_sample(sc):
    N, C = sc.track.total_laps, len(sc.compounds)
    return RaceSample(np.zeros(N, int), np.zeros(N, int), np.zeros(N), np.ones(C), np.zeros(6))


def test_mc_without_randomness_equals_deterministic(monza):
    plan = DPOptimizer(monza).solve()
    out = simulate(monza, FixedPlanPolicy(monza, plan), _quiet_sample(monza))
    assert out.total_time == pytest.approx(plan.expected_time, rel=1e-9)
    assert out.pit_laps == plan.pit_laps


def test_mc_common_random_numbers_and_ranking(monza):
    mc = MonteCarloSimulator(monza, n_sims=150, seed=1)
    plan = DPOptimizer(monza).solve()
    res = mc.compare({"dp": DPReplanPolicy(monza), "plan": FixedPlanPolicy(monza, plan),
                      "plan_sc": SafetyCarRulePolicy(monza, plan)})
    df = risk_table(res).set_index("strategia")
    # polityka zamkniętej pętli nie może być istotnie gorsza od sztywnego planu
    assert df.loc["dp", "średnia [s]"] <= df.loc["plan", "średnia [s]"] + 0.2
    assert df["P(najlepsza)"].sum() == pytest.approx(1.0)


# ---------------------------------------------------------------- wrażliwość, kalibracja
def test_sensitivity_pit_loss_changes_stop_count(monza):
    df = sweep(monza, "pit_loss", [8, 24, 40])
    assert df.loc[0, "postoje"] >= df.loc[2, "postoje"]
    assert 0 <= robustness(monza, "pit_loss", 0.1, 5) <= 1


def test_calibration_on_synthetic_laps():
    rng = np.random.default_rng(3)
    true = {"SOFT": (-0.6, CliffDegradation(0.08, 10, 0.02)), "MEDIUM": (-0.3, LinearDegradation(0.05)),
            "HARD": (0.0, LinearDegradation(0.03))}
    rows = []
    for j in range(60):
        comp = list(true)[j % 3]
        off, deg = true[comp]
        alpha = 80 + off + rng.normal(0, 0.3)
        for a in range(rng.integers(8, 22)):
            rows.append({"Compound": comp, "StintId": f"s{j}", "Age": a,
                         "FuelCorrected": alpha + deg.delta(a) + rng.normal(0, 0.15)})
    laps = pd.DataFrame(rows)
    fits = fit_compound_models(laps)
    assert set(fits) == {"SOFT", "MEDIUM", "HARD"}
    d = build_scenario_dict(laps, "Synthetic", 50, 22.0)
    offs = {c["name"]: c["pace_offset"] for c in d["compounds"]}
    assert offs["SOFT"] == pytest.approx(-0.6, abs=0.25)
    assert offs["HARD"] == 0.0


# ---------------------------------------------------------------- przepisy i ściąganie
def test_max_stint_laps_forces_extra_stop(monza):
    import copy
    sc = copy.deepcopy(monza)
    sc.regulations.max_stint_laps = 20
    st = DPOptimizer(sc).solve()
    assert all(s.length <= 20 for s in st.stints) and st.n_stops >= 2


def test_min_pit_stops(monza):
    import copy
    sc = copy.deepcopy(monza)
    sc.regulations.min_pit_stops = 2
    assert DPOptimizer(sc).solve().n_stops >= 2


def test_shrinkage_pulls_uncertain_estimates_more():
    from f1strategy.data.calibration import shrink
    res = {"compounds": ["SOFT", "HARD"],
           "offset": {"SOFT": (2.0, 1.0), "HARD": (0.0, 0.0)},
           "rate": {"SOFT": (0.10, 0.001), "HARD": (0.05, 0.001)}, "curvature": {}}
    pri = {("off", "SOFT"): (-0.3, 0.1 ** 2, 10), ("k", "SOFT"): (0.08, 0.02 ** 2, 10)}
    out = shrink(res, pri)
    assert abs(out["offset"]["SOFT"][0] - (-0.3)) < 0.1      # duże se -> blisko priora
    assert abs(out["rate"]["SOFT"][0] - 0.10) < 0.001        # małe se -> prawie bez zmian


# ---------------------------------------------------------------- pula kompletów opon
def _with_sets(sc, sets):
    import copy
    from f1strategy.models import TyreSet
    s = copy.deepcopy(sc)
    s.tyre_sets = [TyreSet(*x) for x in sets]
    return s


def test_unlimited_pool_equals_generous_pool(monza):
    a = DPOptimizer(monza).solve()
    b = DPOptimizer(_with_sets(monza, [("SOFT", 0, 4), ("MEDIUM", 0, 4), ("HARD", 0, 4)])).solve()
    assert a.expected_time == pytest.approx(b.expected_time, rel=1e-12)


def test_pool_limits_number_of_sets(bahrain):
    sc = _with_sets(bahrain, [("SOFT", 0, 1), ("MEDIUM", 0, 1), ("HARD", 0, 2)])
    st = DPOptimizer(sc).solve()
    from collections import Counter
    cnt = Counter(st.compounds)
    assert cnt["SOFT"] <= 1 and cnt["MEDIUM"] <= 1 and cnt["HARD"] <= 2


def test_used_sets_are_slower_and_respected(monza):
    new = DPOptimizer(_with_sets(monza, [("SOFT", 0, 2), ("HARD", 0, 2)])).solve()
    used = DPOptimizer(_with_sets(monza, [("SOFT", 5, 2), ("HARD", 0, 2)])).solve()
    assert used.expected_time >= new.expected_time
    for s in used.stints:
        if s.compound == "SOFT":
            assert s.start_age == 5


def test_pool_dp_matches_ranking(bahrain):
    from f1strategy.models import TYPICAL_RACE_SETS, TyreSet
    import copy
    sc = copy.deepcopy(bahrain)
    sc.tyre_sets = [TyreSet(**t) for t in TYPICAL_RACE_SETS]
    assert enumerate_strategies(sc)[0].expected_time == pytest.approx(DPOptimizer(sc).solve().expected_time)


def test_mc_with_pool_runs(bahrain):
    from f1strategy.models import TYPICAL_RACE_SETS, TyreSet
    import copy
    sc = copy.deepcopy(bahrain)
    sc.tyre_sets = [TyreSet(**t) for t in TYPICAL_RACE_SETS]
    plan = DPOptimizer(sc).solve()
    out = simulate(sc, FixedPlanPolicy(sc, plan), _quiet_sample(sc))
    assert out.total_time == pytest.approx(plan.expected_time, rel=1e-9)


# ---------------------------------------------------------------- pojedynek / undercut
def _quiet_sc(sc):
    import copy
    s = copy.deepcopy(sc)
    s.events.p_safety_car = s.events.p_vsc = s.events.p_rain = 0.0
    s.driver.lap_time_std = 1e-9
    s.events.deg_uncertainty = 1e-9
    s.events.pit_loss_std = 1e-9
    s.events.p_slow_stop = 0.0
    return s


def test_duel_equal_cars_cannot_pass(bahrain):
    from f1strategy.duel import DuelParams, simulate_duel
    sc = _quiet_sc(bahrain)
    best = DPOptimizer(sc).solve()
    o = simulate_duel(sc, best, best, _quiet_sample(sc), DuelParams(start_gap=1.5),
                      np.random.default_rng(0))
    assert not o.ahead and o.final_gap < 0


def test_undercut_beats_same_lap_stop_when_overtaking_is_hard(bahrain):
    from f1strategy.duel import DuelParams, shift_first_stop, simulate_duel
    sc = _quiet_sc(bahrain)
    best = DPOptimizer(sc).solve()
    p = DuelParams(start_gap=1.0, overtake_threshold=5.0, outlap_penalty=0.0)
    same = simulate_duel(sc, best, best, _quiet_sample(sc), p, np.random.default_rng(0))
    under = simulate_duel(sc, shift_first_stop(best, -2), best, _quiet_sample(sc), p,
                          np.random.default_rng(0))
    assert under.final_gap > same.final_gap


# ---------------------------------------------------------------- neutralizacje / stochastyczne DP
def test_neutralisation_periods_from_track_status():
    from types import SimpleNamespace
    from f1strategy.data.fastf1_loader import format_periods, neutralisation_periods, parse_periods
    status = {1: "14", 2: "4", 3: "41", 4: "1", 10: "6", 11: "671", 12: "1", 20: "5", 21: "1"}
    rows = []
    for lap in range(1, 25):
        for pos, drv in ((1, "VER"), (2, "LEC")):
            rows.append({"LapNumber": lap, "Position": pos, "Driver": drv,
                         "TrackStatus": status.get(lap, "1") if pos == 1 else "1"})
    per = neutralisation_periods(SimpleNamespace(laps=pd.DataFrame(rows)))
    assert per == [("SC", 1, 3), ("VSC", 10, 11), ("RED", 20, 20)]
    assert parse_periods(format_periods(per)) == per


def test_neutralisation_model_shrinks_towards_overall_rate():
    from f1strategy.data.calibration import neutralisation_model
    meta = pd.DataFrame({
        "Year": [2022, 2023, 2022, 2023, 2022, 2023, 2022, 2023],
        "Event": ["A", "A", "B", "B", "C", "C", "D", "D"],
        "Wet": [False] * 8,
        "Neutralizacje": ["SC:1-4", "SC:20-24", "", "", "", "VSC:5-6", "SC:30-33", ""]})
    est_a = neutralisation_model(meta, "A")
    est_b = neutralisation_model(meta, "B")
    overall = 3 / 8
    assert overall < est_a["p_safety_car"] < 1.0        # 2/2 ściągnięte w dół
    assert 0.0 < est_b["p_safety_car"] < overall        # 0/2 ściągnięte w górę
    assert est_a["p_sc_lap1"] == pytest.approx(1 / 8)
    assert est_a["sc_duration"][0] >= 4


def test_stochastic_dp_equals_deterministic_without_neutralisations(bahrain):
    import copy
    from f1strategy.stochastic import StochasticDPOptimizer
    sc = copy.deepcopy(bahrain)
    sc.events.p_safety_car = sc.events.p_vsc = 0.0
    st = StochasticDPOptimizer(sc)
    det = DPOptimizer(sc).solve()
    assert st.expected_time == pytest.approx(det.expected_time, rel=1e-12)
    assert st.nominal.label() == det.label()


def test_stochastic_dp_pits_under_sc_and_is_not_worse_in_mc(bahrain):
    import copy
    from f1strategy.metrics import paired_difference
    from f1strategy.montecarlo import SC as SC_
    from f1strategy.stochastic import StochasticDPOptimizer, StochasticDPPolicy
    sc = copy.deepcopy(bahrain)
    sc.events.p_safety_car = 0.9
    opt = StochasticDPOptimizer(sc)
    plan = opt.nominal
    t0 = opt.slick_idx[opt.start_t]
    counts = [0] * len(opt.all_types)
    counts[t0] = 1
    lap = plan.pit_laps[0] - 3
    age = opt.all_types[t0].age + lap
    assert opt.decide(lap, t0, age, counts, SC_) is not None          # tańszy postój pod SC
    det = DPReplanPolicy(sc)
    mc = MonteCarloSimulator(sc, n_sims=300, seed=3)
    r = mc.compare({"det": det, "sto": StochasticDPPolicy(sc, weather_fallback=det)})
    d = paired_difference(r["sto"].times, r["det"].times)
    assert d["95% PU do"] > -0.5                                       # nie gorsze od det.


# ---------------------------------------------------------------- tryby: w trakcie wyścigu / co jeśli
def test_live_options_consistent_with_simulation(bahrain):
    from f1strategy.live import LiveAdvisor, RaceSituation, _OptionPolicy
    adv = LiveAdvisor(bahrain)
    st = adv.start_state(RaceSituation(15, "MEDIUM", 15, 0, [], "GREEN"))
    rp = DPReplanPolicy(bahrain, adv.opt)
    opts = adv.deterministic_options(st, 6)
    assert opts and not any("INTERMEDIATE" in o["opcja"] for o in opts)
    for op in opts:
        out = simulate(bahrain, _OptionPolicy(rp, op["zjazd"], op["typ"]), _quiet_sample(bahrain), start=st)
        assert out.total_time == pytest.approx(op["det"], rel=1e-9)


def test_live_from_start_state_matches_full_race(monza):
    """Plan od stanu w połowie wyścigu + czas już przejechany = czas całego wyścigu."""
    from f1strategy.live import LiveAdvisor, RaceSituation
    plan = DPOptimizer(monza).solve()
    first = plan.stints[0]
    lap = first.end_lap - 3
    adv = LiveAdvisor(monza)
    st = adv.start_state(RaceSituation(lap, first.compound, lap, 0, [], "GREEN"))
    best = min(adv.deterministic_options(st, 10), key=lambda o: o["det"])
    done = float(LapTimeModel(monza).stint_cost(monza.compound_index(first.compound), 1, lap, 0))
    assert done + best["det"] == pytest.approx(plan.expected_time, rel=1e-9)
    assert best["zjazd"] == first.end_lap


def test_deg_multiplier_estimation(monza):
    from f1strategy.live import estimate_deg_multiplier
    m = LapTimeModel(monza)
    c = monza.compound_index("MEDIUM")
    d = monza.compounds[c].degradation
    N = monza.track.total_laps
    obs = [(l, l, m.lap_time(l, c, l) + 0.4 * float(d.delta(l)) * (1 + m.kappa * (N - l) / N))
           for l in range(3, 15)]
    mult, _ = estimate_deg_multiplier(monza, "MEDIUM", obs)
    assert mult == pytest.approx(1.4, abs=0.05)


def test_live_rejects_more_sets_than_available(bahrain):
    import copy
    from f1strategy.live import LiveAdvisor, RaceSituation
    from f1strategy.models import TyreSet
    sc = copy.deepcopy(bahrain)
    sc.tyre_sets = [TyreSet("HARD", 0, 1), TyreSet("MEDIUM", 0, 2)]
    with pytest.raises(ValueError):
        LiveAdvisor(sc).start_state(RaceSituation(30, "HARD", 10, 0, [("HARD", 0)], "GREEN"))


def test_whatif_hindsight_is_lower_bound(bahrain):
    from f1strategy.whatif import Event, evaluate_scenario
    for evs in ([Event("SC", 15, 4)], [Event("SC", 30, 4)], [Event("VSC", 12, 2), Event("SC", 40, 5)]):
        df = evaluate_scenario(bahrain, evs).set_index("polityka")
        best = df.loc["Optimum z wiedzą z góry", "czas [s]"]
        assert (df["czas [s]"] >= best - 1e-6).all()


def test_whatif_without_events_equals_plan(monza):
    from f1strategy.whatif import evaluate_scenario
    df = evaluate_scenario(monza, []).set_index("polityka")
    t = DPOptimizer(monza).solve().expected_time
    assert df.loc["Plan sztywny", "czas [s]"] == pytest.approx(t, rel=1e-9)
    assert df.loc["Optimum z wiedzą z góry", "czas [s]"] == pytest.approx(t, rel=1e-9)


# ---------------------------------------------------------------- model dwupoziomowy
def _synthetic_field(seed=0):
    """Dane syntetyczne: znany profil mieszanek i mnożniki torów."""
    rng = np.random.default_rng(seed)
    kappa = {"SOFT": 1.5, "MEDIUM": 1.0, "HARD": 0.7}
    off = {"SOFT": -0.4, "MEDIUM": -0.15, "HARD": 0.0}
    sev = {"A GP": 0.03, "B GP": 0.08, "C GP": 0.12}
    rows, tot = [], {}
    for ev, s in sev.items():
        for year in (2022, 2023):
            N = 50
            tot[(year, ev)] = N
            for d in range(10):
                beta = 80 + rng.normal(0, 0.5)
                seq = [("MEDIUM", "HARD"), ("HARD", "MEDIUM"), ("SOFT", "HARD"), ("MEDIUM", "SOFT")][d % 4]
                pit = int(rng.integers(15, 30))
                for lap in range(2, N + 1):
                    k = 0 if lap <= pit else 1
                    c = seq[k]
                    age = (lap - 1) if k == 0 else (lap - pit - 1)
                    t = beta + off[c] + s * kappa[c] * age + 0.06 * (N - lap) + rng.normal(0, 0.1)
                    rows.append({"Year": year, "Event": ev, "Driver": f"D{d}", "Compound": c, "Age": float(age),
                                 "LapNumber": lap, "LapTimeSeconds": t, "Stint": k + 1})
    return pd.DataFrame(rows), tot, kappa, off, sev


def test_hierarchical_recovers_profile_and_severity():
    from f1strategy.data.hierarchical import fit_hierarchical
    laps, tot, kappa, off, sev = _synthetic_field()
    m = fit_hierarchical(laps, tot, min_laps_track=10)
    for c in kappa:
        assert m.kappa[c] == pytest.approx(kappa[c] / kappa["MEDIUM"], rel=0.05)
        assert m.offset[c] == pytest.approx(off[c], abs=0.05)
    for ev, s in sev.items():
        assert m.rate(ev, "MEDIUM") == pytest.approx(s, rel=0.05)
        assert m.fuel[ev] == pytest.approx(0.06, abs=0.005)
    assert all(b >= a - 1e-6 for a, b in zip(m.rss_history[1:], m.rss_history[:-1]))   # RSS nie rośnie


def test_hierarchical_scenario_is_valid():
    from f1strategy.data.hierarchical import build_scenario_hierarchical, fit_hierarchical
    from f1strategy.models import RaceScenario
    laps, tot, *_ = _synthetic_field()
    m = fit_hierarchical(laps, tot, min_laps_track=10)
    d = build_scenario_hierarchical(m, laps[laps.Event == "B GP"], "B GP", "B", 50, 22.0)
    sc = RaceScenario.from_dict(d)
    offs = {c.name: c.pace_offset for c in sc.compounds if c.is_slick}
    assert offs["SOFT"] < offs["MEDIUM"] < offs["HARD"] == 0.0
    assert DPOptimizer(sc).solve().n_stops >= 1
