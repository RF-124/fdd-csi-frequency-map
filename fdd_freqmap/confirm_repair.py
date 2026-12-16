"""
CONFIRMATION TEST OF THE REPAIR (experiment 14) - pre-registered 30 Nov 2026, before any data was downloaded or run.

Why: the main study (experiment 12) showed that 5 DL reports work for large frequency-mapping failures, but that
narrow claim was formed after seeing the results (3 scenarios). This test checks it on 6 scenarios never used before.

Claim tested: "when the frequency mapping fails badly, 5 DL reports + ARL-only adaptation + the switch recover at
least half of the 40-report gain, and never make things worse."

Scenarios (chosen by a rule derived from the diagnosis, before seeing any result on them): NLOS trained channel models
(CDL-A, CDL-C) at the untrained delay spreads 200 and 400 ns, at trained speeds, excluding A-200-10 and A-400-10
(already used):  C-200-10, C-400-10, A-200-1, A-400-1, A-200-30, A-400-30.

Method: identical to the main study (fdd_freqmap/fewshot_study.py, same code): pool = samples 0-39, held-out = 50-99,
k in {5, 40}, 3 draws (seeds 100-102), ARL only, Adam, 30 steps, lr 1e-4, input SNR 10 dB, switch at 0.54.

Rule:
  Eligible scenario = switch on in >= 2 of 3 draws at k = 5 AND mean 40-report gain >= 1 dB.
  Fewer than 3 eligible scenarios -> INCONCLUSIVE.
  C1 Enough  : in at least 2/3 of the eligible scenarios (rounded up), mean 5-report gain (with switch) >= 50 % of the
               mean 40-report gain.
  C2 Reliable: no single 5-report draw (with switch) in an eligible scenario is negative.
  PASS = C1 and C2.
Recorded without pass/fail: frozen held-out NMSE, NMSE after adaptation, always-adapt gains.

Result (30 Nov 2026, 80 min on an RTX 3050 Ti): PASS - 6 of 6 eligible, 77-101 % of the 40-report gain, all 18 draws
positive (worst +1.97 dB). NMSE after 5 reports is still 0.58-1.09 (median over the 27 training conditions: 0.17).

  python experiments/14_confirm_repair.py                  run (GPU) + verdict
  python experiments/14_confirm_repair.py --verdict-only   verdict from the stored results (CPU, seconds)
Output: results/week6_confirm_repair.json, results/VERDICT_confirm.txt
"""
import json
import math
import statistics as st
import sys

from fdd_freqmap.paths import RESULTS_DIR

SCENARIOS = "C-200-10,C-400-10,A-200-1,A-400-1,A-200-30,A-400-30"
OUT = "week6_confirm_repair.json"
SWITCH = 0.54
ARGS = ["--only", SCENARIOS, "--ks", "5,40", "--draws", "3", "--full-at", "", "--out", OUT, "--verdict", ""]


def verdict(path=None):
    src = path or RESULTS_DIR / OUT
    res = json.loads(src.read_text())["results"]
    lines = ["CONFIRMATION TEST OF THE REPAIR - VERDICT (rule fixed 2026-11-30 before the run; see fdd_freqmap/confirm_repair.py)",
             "=" * 78,
             "Gains in dB on held-out samples (samples 50-99), mean of the draws. Switch: adapt only if the frozen NMSE on",
             f"the k reports > {SWITCH}. 'no sw.' = always adapt (recorded, not part of the rule).", "",
             f"{'scenario':<11}{'frozen NMSE':>12}{'switch on@5':>12}{'5 rep.':>8}{'worst':>8}{'40 rep.':>9}"
             f"{'share':>8}{'NMSE@5':>8}{'5 rep. no sw.':>15}  eligible?"]
    eligible = []
    for r in res:
        name = f"{r['cm']}-{r['ds_ns']}-{r['ms']}"
        runs5 = [x for x in r["runs"] if x["k"] == 5 and x["kind"] == "arl"]
        runs40 = [x for x in r["runs"] if x["k"] == 40 and x["kind"] == "arl"]
        if not runs5 or not runs40:
            continue
        on = lambda x: x["frozen_err_on_reports"] > SWITCH
        g5 = [x["gain_db"] if on(x) else 0.0 for x in runs5]
        g40 = [x["gain_db"] if on(x) else 0.0 for x in runs40]
        nmse5 = st.mean(x["final_dl"] if on(x) else r["frozen_dl"] for x in runs5)
        on5 = sum(on(x) for x in runs5)
        m5, m40 = st.mean(g5), st.mean(g40)
        share = m5 / m40 if m40 > 0 else float("nan")
        elig = on5 >= math.ceil(2 * len(runs5) / 3) and m40 >= 1.0
        if elig:
            eligible.append((name, m5, min(g5), m40))
        lines.append(f"{name:<11}{r['frozen_dl']:>12.3f}{on5:>9d}/{len(runs5)} {m5:>+8.2f}{min(g5):>+8.2f}{m40:>+9.2f}"
                     f"{100 * share:>7.0f}%{nmse5:>8.2f}{st.mean(x['gain_db'] for x in runs5):>+15.2f}"
                     f"  {'yes' if elig else '-'}")
    lines.append("")
    if len(eligible) < 3:
        lines.append(f"INCONCLUSIVE: only {len(eligible)} eligible scenario(s); the rule needs at least 3.")
    else:
        need = math.ceil(2 * len(eligible) / 3)
        half = [e for e in eligible if e[1] >= 0.5 * e[3]]
        c1, worst = len(half) >= need, min(e[2] for e in eligible)
        c2 = worst >= 0
        lines += [f"C1 Enough  : {'PASS' if c1 else 'FAIL'}  ({len(half)} of {len(eligible)} eligible scenarios reach half "
                  f"of the 40-report gain; need >= {need})",
                  f"C2 Reliable: {'PASS' if c2 else 'FAIL'}  (worst single 5-report draw {worst:+.2f} dB; need >= 0)",
                  "", f"OVERALL: {'PASS' if (c1 and c2) else 'FAIL'}"]
    if len(res) < 6:
        lines.append(f"\nNOTE: only {len(res)} of 6 scenarios are in the result file - the run is not finished.")
    text = "\n".join(lines) + "\n"
    print(text)
    (RESULTS_DIR / "VERDICT_confirm.txt").write_text(text, encoding="utf-8")
    print("saved", RESULTS_DIR / "VERDICT_confirm.txt")


def main():
    extra = [x for x in sys.argv[1:] if x != "--verdict-only"]
    if "--verdict-only" not in sys.argv:
        from fdd_freqmap.fewshot_study import main as study
        sys.argv = [sys.argv[0]] + ARGS + extra          # extra options (e.g. --tiny --device cpu) override ARGS
        study()
    verdict()


if __name__ == "__main__":
    main()
