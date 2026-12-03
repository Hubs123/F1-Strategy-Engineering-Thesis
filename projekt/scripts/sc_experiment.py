"""Eksperyment: deterministyczne DP z re-planowaniem vs stochastyczne DP (łańcuch Markowa SC/VSC).

    python scripts/sc_experiment.py --data data_out --sims 2000 --out wyniki

Dla wybranych torów (scenariusze skalibrowane z danych) i wariantów parametrów
(P(SC), strata na postój) porównuje polityki na tych samych scenariuszach losowych
(wspólne liczby losowe) i raportuje sparowaną różnicę czasu z 95% przedziałem ufności.
"""
import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1strategy.gui import core as G  # noqa: E402
from f1strategy.metrics import paired_difference  # noqa: E402
from f1strategy.montecarlo import MonteCarloSimulator  # noqa: E402
from f1strategy.policies import DPReplanPolicy, FixedPlanPolicy  # noqa: E402
from f1strategy.stochastic import StochasticDPPolicy  # noqa: E402

EVENTS = ["Italian Grand Prix", "Bahrain Grand Prix", "Singapore Grand Prix"]
VARIANTS = [("z danych", None, None), ("P(SC)=0,9", 0.9, None), ("P(SC)=0,9, postój 30 s", 0.9, 30.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_out")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="wyniki")
    a = ap.parse_args()
    rows = []
    for ev in EVENTS:
        d = G.scenario_from_data(a.data, ev)
        base = G.build_scenario(d, G.Params.from_scenario(d))
        for name, psc, pit in VARIANTS:
            sc = copy.deepcopy(base)
            if psc is not None:
                sc.events.p_safety_car = psc
            if pit is not None:
                sc.track.pit_loss = pit
            det = DPReplanPolicy(sc)
            sto = StochasticDPPolicy(sc, weather_fallback=det)
            mc = MonteCarloSimulator(sc, a.sims, seed=a.seed)
            r = mc.compare({"fix": FixedPlanPolicy(sc, det.plan, det), "det": det, "sto": sto})
            vs_det = paired_difference(r["sto"].times, r["det"].times)
            vs_fix = paired_difference(r["det"].times, r["fix"].times)
            rows.append({
                "GP": ev.replace(" Grand Prix", ""), "wariant": name,
                "P(SC)": sc.events.p_safety_car, "P(SC start)": sc.events.p_sc_lap1,
                "strata postoju [s]": round(sc.track.pit_loss, 1),
                "plan DP det.": det.plan.label(), "plan nominalny DP stoch.": sto.opt.nominal.label(),
                "zysk re-plan vs plan sztywny [s]": vs_fix["średnia [s]"],
                "zysk stoch. vs re-plan [s]": vs_det["średnia [s]"],
                "95% PU od": vs_det["95% PU od"], "95% PU do": vs_det["95% PU do"],
                "stoch. lepsze [%]": vs_det["a lepsza [%]"], "stoch. gorsze [%]": vs_det["a gorsza [%]"],
            })
            print(rows[-1]["GP"], name, f"{rows[-1]['zysk stoch. vs re-plan [s]']:.2f} s")
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "sc_stochastyczne_dp.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
