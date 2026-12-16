"""
Compare our re-run of the authors' FDD test (experiments/01_reproduce_csi4cast_fdd.py) with their published result.

Reads the authors' original result folder (20260225_144305) and the newest other run folder in
CSI-4CAST/z_artifacts/outputs/testing/prediction_performance/MODEL/FDD/regular/slice_0/.
Output: printed summary + results/week2_job139_vs_published.csv. No GPU needed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.paths import CSI4CAST_ROOT, RESULTS_DIR  # noqa: E402

PUBLISHED_RUN = "20260225_144305"


def main():
    base = CSI4CAST_ROOT / "z_artifacts/outputs/testing/prediction_performance/MODEL/FDD/regular/slice_0"
    runs = sorted(p.name for p in base.iterdir() if p.is_dir() and p.name != PUBLISHED_RUN)
    if not runs:
        sys.exit("No re-run found - run experiments/01_reproduce_csi4cast_fdd.py first.")
    ref = pd.read_csv(base / PUBLISHED_RUN / "result.csv")
    mine = pd.read_csv(base / runs[-1] / "result.csv")
    arr = lambda s: np.array([float(x) for x in str(s).strip("[]").split()])
    m = mine.merge(ref, on=["cm", "ds", "ms", "noise_type", "noise_degree"], suffixes=("_m", "_p"))
    rows = []
    for _, r in m.iterrows():
        a, b, sd = arr(r.nmse_mean_m).mean(), arr(r.nmse_mean_p).mean(), arr(r.nmse_std_p).mean()
        rows.append(dict(cm=r.cm, ds_ns=round(r.ds * 1e9), ms=r.ms, snr=r.noise_degree, ours=a, published=b,
                         diff_db=10 * np.log10(a / b), z=(a - b) / (np.sqrt(2) * sd / np.sqrt(100)),
                         se_ours=arr(r.se_mean_m).mean(), se_published=arr(r.se_mean_p).mean()))
    d = pd.DataFrame(rows)
    print(f"scenarios matched: {len(d)} (our run: {runs[-1]})")
    print(f"average NMSE  ours {10*np.log10(d.ours.mean()):.2f} dB | published {10*np.log10(d.published.mean()):.2f} dB")
    print(f"average SE    ours {d.se_ours.mean():.3f} | published {d.se_published.mean():.3f} bit/s/Hz")
    print(f"median |diff| {d.diff_db.abs().median():.3f} dB, max |diff| {d.diff_db.abs().max():.3f} dB, "
          f"within sampling noise (|z|<2): {100*(d.z.abs()<2).mean():.0f}%")
    d.to_csv(RESULTS_DIR / "week2_job139_vs_published.csv", index=False)


if __name__ == "__main__":
    main()
