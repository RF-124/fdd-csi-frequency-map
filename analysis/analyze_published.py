"""
Analysis of the published CSI-4CAST results: where do learned FDD predictors break?

Input : results/published_generalization_all.csv   (make it with build_published_table.py)
Output: printed tables + results/published_bump_stats.csv (Table II) + results/published_robustness.csv

Key test ("between trained values"): at an untrained value lying between two trained ones
  - delay spread 200 ns (between the trained 100 and 300 ns), 50 ns (between 30 and 100);
  - untrained speeds 3..27 m/s (between the trained 1, 10, 30 m/s, used as the control);
is the error worse than at BOTH trained neighbours? Paired FDD vs TDD of the same architecture.
Matched cases: trained channel models A, C, D x the other axis at trained values x 6 SNRs.
No GPU needed (seconds). Requires pandas and numpy.
"""
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
LEARNED = ["MODEL", "LLM4CP", "RNN", "STEMGNN", "CNN"]          # MODEL = CSI-4CAST
NAMES = {"MODEL": "CSI-4CAST", "LLM4CP": "LLM4CP", "RNN": "RNN", "STEMGNN": "STEMGNN", "CNN": "CNN"}
SPEED_PAIRS = [(3, 1, 10), (6, 1, 10), (9, 1, 10), (12, 10, 30), (15, 10, 30), (18, 10, 30), (21, 10, 30),
               (24, 10, 30), (27, 10, 30)]


def sign_test_p(x):
    """Two-sided sign test p-value for 'median of x is 0'."""
    n = int((x != 0).sum())
    k = int((x > 0).sum())
    return min(1.0, sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) * 2 / 2 ** n)


def main():
    d = pd.read_csv(RESULTS / "published_generalization_all.csv")
    seen_cm, seen_ds, seen_ms = ["A", "C", "D"], [30, 100, 300], [1, 10, 30]

    def bump_ds(m, sc, val, lo, hi):
        s = d[(d.model == m) & (d.scenario == sc) & d.cm.isin(seen_cm) & d.ms.isin(seen_ms)]
        g = s.set_index(["cm", "ms", "snr_db", "ds_ns"])["nmse_mean"].unstack()
        return g[val] - np.maximum(g[lo], g[hi])

    def bump_ms(m, sc):
        s = d[(d.model == m) & (d.scenario == sc) & d.cm.isin(seen_cm) & d.ds_ns.isin(seen_ds)]
        g = s.set_index(["cm", "ds_ns", "snr_db", "ms"])["nmse_mean"].unstack()
        return pd.concat([g[v] - np.maximum(g[lo], g[hi]) for v, lo, hi in SPEED_PAIRS])

    print("Median NMSE (FDD / TDD) by delay spread; trained channel models and speeds, all SNRs")
    sel = d[d.cm.isin(seen_cm) & d.ms.isin(seen_ms)]
    for sc in ["FDD", "TDD"]:
        t = sel[(sel.scenario == sc) & sel.model.isin(LEARNED)].groupby(["model", "ds_ns"])["nmse_mean"].median().unstack()
        print(f"\n{sc}:\n{t.loc[LEARNED].round(3)}")

    rows = []
    for m in LEARNED:
        f, t = bump_ds(m, "FDD", 200, 100, 300), bump_ds(m, "TDD", 200, 100, 300)
        f50 = bump_ds(m, "FDD", 50, 30, 100)
        sp = bump_ms(m, "FDD")
        diff = (f - t).dropna()
        rows.append({"model": NAMES[m], "matched_cases": len(diff),
                     "fdd200_worse_than_both_pct": 100 * (f > 0).mean(),
                     "fdd200_extra_nmse_median": f.median(), "tdd200_extra_nmse_median": t.median(),
                     "fdd_worse_than_tdd_pct": 100 * (diff > 0).mean(), "sign_test_p": sign_test_p(diff),
                     "fdd50_worse_than_both_pct": 100 * (f50 > 0).mean(),
                     "fdd_untrained_speed_worse_than_both_pct": 100 * (sp > 0).mean()})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nBetween-trained-values test (absolute NMSE above the worse trained neighbour):")
    print(out.round(4).to_string(index=False))
    out.to_csv(RESULTS / "published_bump_stats.csv", index=False)
    print(f"\nsaved {RESULTS / 'published_bump_stats.csv'}")
    robustness(d)


def robustness(d):
    """Robustness checks of the 200 ns result (paper, Section IV): per SNR, all speeds (pooled and each speed
    separately), NLOS only and LOS only (paired FDD vs TDD), classical Wiener filter."""
    def bump(sub):
        g = sub.set_index(["model", "cm", "ms", "snr_db", "ds_ns"])["nmse_mean"].unstack()
        worse = np.maximum(g[100], g[300])
        return g[200] - worse, 10 * np.log10(g[200]) - 10 * np.log10(worse)

    rows = []
    base = d[d.model.isin(LEARNED) & d.cm.isin(["A", "C", "D"])]
    for sc in ("FDD", "TDD"):                                   # 1. every SNR, 5 learned models pooled, trained speeds
        b, bdb = bump(base[(base.scenario == sc) & base.ms.isin([1, 10, 30])])
        for snr, x in b.groupby(level="snr_db"):
            rows.append({"check": "per_snr", "scenario": sc, "group": f"snr {snr} dB", "cases": len(x),
                         "worse_than_both_pct": 100 * (x > 0).mean(),
                         "median_extra_db": bdb.xs(snr, level="snr_db").median()})
        b, _ = bump(base[base.scenario == sc])                  # 2. all 17 speeds, pooled ...
        rows.append({"check": "all_speeds", "scenario": sc, "group": "5 learned models", "cases": len(b),
                     "worse_than_both_pct": 100 * (b > 0).mean()})
        for ms, x in b.groupby(level="ms"):                     # ... and each speed separately (90 cases each)
            rows.append({"check": "per_speed", "scenario": sc, "group": f"{ms} m/s", "cases": len(x),
                         "worse_than_both_pct": 100 * (x > 0).mean()})
    nlos = d[d.cm.isin(["A", "C"]) & d.ms.isin([1, 10, 30])]   # 3. NLOS only: FDD bump above TDD bump (paired)
    for m in LEARNED:
        bf, _ = bump(nlos[(nlos.model == m) & (nlos.scenario == "FDD")])
        bt, _ = bump(nlos[(nlos.model == m) & (nlos.scenario == "TDD")])
        diff = (bf - bt).dropna()
        rows.append({"check": "nlos_fdd_above_tdd", "scenario": "FDD-TDD", "group": NAMES[m], "cases": len(diff),
                     "worse_than_both_pct": 100 * (diff > 0).mean()})
    los = d[(d.cm == "D") & d.ms.isin([1, 10, 30])]            # 3b. LOS only (CDL-D), same paired comparison
    for m in LEARNED:
        bf, _ = bump(los[(los.model == m) & (los.scenario == "FDD")])
        bt, _ = bump(los[(los.model == m) & (los.scenario == "TDD")])
        diff = (bf - bt).dropna()
        rows.append({"check": "los_fdd_above_tdd", "scenario": "FDD-TDD", "group": NAMES[m], "cases": len(diff),
                     "worse_than_both_pct": 100 * (diff > 0).mean()})
    w = d[(d.model == "WIENER") & d.cm.isin(["A", "C", "D"]) & d.ms.isin([1, 10, 30])]   # 4. classical baseline
    for (sc, ds), x in w.groupby(["scenario", "ds_ns"])["nmse_mean"]:
        rows.append({"check": "wiener_median_nmse", "scenario": sc, "group": f"{ds} ns", "cases": len(x),
                     "median_nmse": x.median()})
    out = pd.DataFrame(rows)
    print("\nRobustness checks of the 200 ns result:")
    print(out.round(3).to_string(index=False))
    out.to_csv(RESULTS / "published_robustness.csv", index=False)
    print(f"\nsaved {RESULTS / 'published_robustness.csv'}")


if __name__ == "__main__":
    main()
