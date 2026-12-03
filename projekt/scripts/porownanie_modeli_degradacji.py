"""Porównanie modeli degradacji opon: kalibracja osobna dla toru vs model dwupoziomowy.

    python scripts/porownanie_modeli_degradacji.py --data data_out --out wyniki

1. Predykcja czasów okrążeń w sezonie niewidzianym przy kalibracji (2024: kalibracja 2022–2023,
   2025: kalibracja 2022–2024). Porównywane są zmiany czasu w obrębie wyścigu danego kierowcy
   (transformacja within), więc wynik nie zależy od tempa samochodu – mierzy tylko model opon i paliwa.
2. Walidacja rekomendacji strategii (zgodność ze stawką / zwycięzcą) – jak w `f1strategy validate`.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1strategy.data.calibration import joint_calibration, shrink, track_priors  # noqa: E402
from f1strategy.data.hierarchical import fit_hierarchical  # noqa: E402
from f1strategy.degradation import _within  # noqa: E402
from f1strategy.models import TYPICAL_RACE_SETS  # noqa: E402
import f1strategy.validation as V  # noqa: E402


def lap_prediction(data_dir):
    laps, meta = V.load_dataset(data_dir)
    dry = V.dry_laps(laps, meta)
    tot = {(int(y), e): int(n) for y, e, n in zip(meta.Year, meta.Event, meta.TotalLaps)}
    rows = []
    for test in [2024, 2025]:
        train = dry[dry.Year < test]
        testd = dry[dry.Year == test]
        hier = fit_hierarchical(train, tot)
        pri = track_priors(train, meta)
        for ev, te in testd.groupby("Event"):
            tr = train[train.Event == ev]
            if tr.Year.nunique() < 2 or ev not in hier.severity:
                continue
            comps = sorted(set(te.Compound) & set(tr.Compound))
            te = te[te.Compound.isin(comps)]
            if te.Compound.nunique() < 2:
                continue
            totd = {int(y): tot[(int(y), ev)] for y in tr.Year.unique()}
            r0 = joint_calibration(tr, totd)
            r1 = shrink(r0, pri)
            N = tot[(test, ev)]
            grp = te.Driver.astype(str).to_numpy()
            yw = _within(te.LapTimeSeconds.to_numpy(float), grp)
            age = te.Age.to_numpy(float)
            fuel = (N - te.LapNumber).to_numpy(float)
            comp = te.Compound.to_numpy()

            def pred(off, rate, g):
                p = (np.array([off.get(c, 0.0) for c in comp]) + np.array([rate.get(c, 0.0) for c in comp]) * age
                     + g * fuel)
                return _within(p, grp)

            P = {
                "tylko paliwo (bez opon)": pred({}, {}, r0["fuel_effect"][0]),
                "osobny dla toru": pred({c: v[0] for c, v in r0["offset"].items()},
                                        {c: max(v[0], 0) for c, v in r0["rate"].items()}, r0["fuel_effect"][0]),
                "osobny dla toru + priory": pred({c: v[0] for c, v in r1["offset"].items()},
                                                 {c: max(v[0], 0) for c, v in r1["rate"].items()}, r1["fuel_effect"][0]),
                "dwupoziomowy": pred(hier.offset, {c: hier.rate(ev, c) for c in hier.kappa}, hier.fuel[ev]),
            }
            for k, p in P.items():
                e = yw - p
                rows.append({"rok": test, "GP": ev, "model": k, "sse": float(e @ e), "n": len(e)})
    df = pd.DataFrame(rows)
    df["RMSE [s]"] = np.sqrt(df.sse / df.n)
    agg = (df.groupby(["rok", "model"])
           .apply(lambda g: pd.Series({"RMSE [s]": np.sqrt(g.sse.sum() / g.n.sum()),
                                       "mediana RMSE toru [s]": g["RMSE [s]"].median(),
                                       "okrążeń": int(g.n.sum()), "torów": g.GP.nunique()}))
           .reset_index())
    return df, agg


def strategy_validation(data_dir):
    res = {}
    for y in [2024, 2025]:
        for name, kw in [("osobny dla toru", dict(use_priors=False, model="track")),
                         ("osobny dla toru + priory", dict(use_priors=True, model="track")),
                         ("dwupoziomowy", dict(model="hier"))]:
            df = V.validate_all(data_dir, y, tyre_pool=TYPICAL_RACE_SETS, **kw)
            res[(y, name)] = V.summary(df)["wszystkie"]
    return pd.DataFrame(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_out")
    ap.add_argument("--out", default="wyniki")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per, agg = lap_prediction(a.data)
    per.to_csv(out / "modele_degradacji_rmse_per_tor.csv", index=False)
    agg.to_csv(out / "modele_degradacji_rmse.csv", index=False)
    pd.set_option("display.width", 220)
    print(agg.round(3).to_string(index=False))
    sv = strategy_validation(a.data)
    sv.to_csv(out / "modele_degradacji_walidacja_strategii.csv")
    print(sv.round(1).to_string())


if __name__ == "__main__":
    main()
