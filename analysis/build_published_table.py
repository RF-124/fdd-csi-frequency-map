"""
Collect the CSI-4CAST authors' PUBLISHED generalization results into one table.

Source : CSI-4CAST/z_artifacts/outputs/testing/prediction_performance/<MODEL>/<TDD|FDD>/generalization/.../result.csv
         (part of the authors' public repository, Apache-2.0).
Output : results/published_generalization_all.csv
         one row per model x scenario (TDD/FDD) x channel model x delay spread x speed x SNR (42,840 rows),
         with the NMSE of each of the 4 predicted steps, their mean, and the mean spectral efficiency.
No GPU needed (a few seconds).
"""
import csv
import glob
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.paths import CSI4CAST_ROOT, RESULTS_DIR  # noqa: E402

MODELS = ["MODEL", "LLM4CP", "STEMGNN", "RNN", "CNN", "WIENER", "NP"]   # MODEL = CSI-4CAST


def nums(s):
    return [float(x) for x in re.findall(r"[-+0-9.eE]+", s)]


def main():
    root = CSI4CAST_ROOT / "z_artifacts" / "outputs" / "testing" / "prediction_performance"
    out = RESULTS_DIR / "published_generalization_all.csv"
    seen, n = set(), 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "scenario", "cm", "ds_ns", "ms", "snr_db", "nmse_s1", "nmse_s2", "nmse_s3", "nmse_s4",
                    "nmse_mean", "se_mean"])
        for m in MODELS:
            for scen in ["TDD", "FDD"]:
                for f in sorted(glob.glob(str(root / m / scen / "generalization" / "slice_*" / "*" / "result.csv"))):
                    for r in csv.DictReader(open(f)):
                        v, se = nums(r["nmse_mean"]), nums(r["se_mean"])
                        key = (m, scen, r["cm"], round(float(r["ds"]) * 1e9), int(float(r["ms"])),
                               int(float(r["noise_degree"])))
                        if key in seen:
                            continue
                        seen.add(key)
                        w.writerow([*key, *[round(x, 6) for x in v], round(st.mean(v), 6), round(st.mean(se), 6)])
                        n += 1
    print(f"wrote {n} rows to {out}")


if __name__ == "__main__":
    main()
