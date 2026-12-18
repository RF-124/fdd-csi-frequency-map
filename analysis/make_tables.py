"""
Make the paper tables as LaTeX files from the result files (no GPU, seconds).

  python analysis/make_tables.py    -> tables/*.tex

Each file is a complete IEEE-style table (booktabs rules, caption, label). In the paper, put
\\usepackage{booktabs} and \\usepackage{array} in the preamble and \\input{tables/table1_between_trained}
where the table should go. Numbers are computed from results/ every time, so the tables always match the result files.
Paper numbering:

  table0_setup.tex            benchmark and adaptation settings (fixed values)                        (Table I)
  table1_between_trained.tex  published results: the between-trained-values test, 5 learned models   (Table II)
  table2_error_split.tex      UL->UL vs UL->DL error of CSI-4CAST per scenario                        (Table III)
  table3_free_uplink.tex      the four free-uplink tests and their verdicts                           (Table IV)
  table4_reports.tex          few-report repair with the switch, 8 scenarios                          (Table V)
  table6_confirm.tex          confirmation on 6 fresh scenarios fixed in advance (experiment 14)      (Table VI)
  table5_realistic.tex        perfect vs noisy vs compressed reports                                  (Table VII)
  table7_spectral_efficiency.tex  spectral efficiency before / after 5 reports (experiment 15;      (Table VIII)
                              additional evaluation, not pre-registered)
"""
import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "tables"
SWITCH = 0.54                      # 2 x the published average NMSE (0.27); fixed before the main study


def load(name):
    return json.loads((RES / name).read_text())


def label(spec):
    """'A-200-10' -> 'A$\\cdot$200', 'A-100-45' -> 'A$\\cdot$100$\\cdot$45'."""
    cm, ds, ms = spec.split("-")
    return f"{cm}$\\cdot${ds}" + ("" if ms == "10" else f"$\\cdot${ms}")


def sgn(x, nd=2):
    if round(x, nd) == 0:                          # avoid "-0.000" for tiny negative values
        x = 0.0
    s = f"{x:+.{nd}f}"
    return s.replace("-", "$-$") if x < 0 else s


def write(name, caption, lab, colspec, header, rows, note=None, wide=False, top=None):
    env = "table*" if wide else "table"
    lines = [f"% made by analysis/make_tables.py from results/ - do not edit by hand; re-run the script instead",
             f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{lab}}}",
             "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
    lines += (top or []) + [" & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        lines.append("\\midrule" if r == "MID" else " & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if note:
        lines += ["\\\\[2pt]", f"\\parbox{{\\linewidth}}{{\\scriptsize {note}}}"]
    lines += [f"\\end{{{env}}}", ""]
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    print("made", name)


def table0():
    rows = [["Carrier frequency", "2.4 GHz"], ["BS / UE antennas", "32 / 1"],
            ["Subcarriers", "300 UL / 150 guard / 300 DL, 30 kHz"], ["UL--DL center gap", "13.5 MHz"],
            ["Input / output", "16 past UL / 4 future DL snapshots, 2.5 ms apart"],
            ["Channel models", "3GPP CDL-A to CDL-E (A--C NLOS, D--E LOS)"],
            ["Training conditions", "CDL-A, C, D $\\times$ 30, 100, 300 ns $\\times$ 1, 10, 30 m/s"],
            ["Input SNR (ours)", "10 dB"],
            "MID",
            ["Adapted parameters", "ARL only: 14.4\\,M of 38.6\\,M (37\\%)"],
            ["Recipe", "Adam, 30 steps, learning rate $10^{-4}$ (whole model: $3\\cdot10^{-5}$)"],
            ["Reports / scoring", "$k$ reports drawn from samples 0--39; scored on samples 50--99"],
            ["Switch", f"adapt only if the frozen NMSE on the $k$ reports $> {SWITCH}$"]]
    write("table0_setup", "Benchmark and adaptation settings.", "tab:setup", "@{}p{2.3cm}p{6.0cm}@{}",
          ["Item", "Value"], rows)


def table1():
    with open(RES / "published_bump_stats.csv", newline="") as f:
        rows_in = list(csv.DictReader(f))
    rows = []
    for r in rows_in:
        p = float(r["sign_test_p"])
        if p < 1e-3:
            m, e = f"{p:.0e}".split("e")
            ptxt = f"${m}\\cdot10^{{{int(e)}}}$" if m != "1" else f"$10^{{{int(e)}}}$"
        else:
            ptxt = f"{p:.2f}"
        rows.append([r["model"], f"{float(r['fdd200_worse_than_both_pct']):.0f}",
                     sgn(float(r["fdd200_extra_nmse_median"])), sgn(float(r["tdd200_extra_nmse_median"]), 3),
                     f"{float(r['fdd_worse_than_tdd_pct']):.0f}", ptxt,
                     f"{float(r['fdd_untrained_speed_worse_than_both_pct']):.0f}"])
    note = ("54 matched cases per model (CDL-A, C, D $\\times$ 1, 10, 30 m/s $\\times$ 6 SNRs). Extra error = median NMSE "
            "above the worse of the two trained neighbors (100 and 300 ns). Last column: untrained speeds "
            "(3--27 m/s) against their trained neighbors, the control. Data: published CSI-4CAST results.")
    write("table1_between_trained",
          "Between-trained-values test at 200\\,ns: FDD (UL$\\to$DL) vs TDD (same band) versions of each architecture.",
          "tab:between", "lcccccc",
          ["Model", "FDD worse (\\%)", "Extra FDD", "Extra TDD", "FDD$>$TDD (\\%)", "Sign test $p$", "Speeds worse (\\%)"],
          rows, note, wide=True)


def table2():
    j = load("week5_detect_decompose.json")
    fam_ul = st.median(r["ul"] for r in j["per_regular"])
    fam_dl = st.median(r["dl"] for r in j["per_regular"])
    known = {"A-30-10", "A-100-10", "A-300-10", "A-100-30"}
    fam_ratio = st.median(r["dl"] / r["ul"] for r in j["per_regular"])
    rows = [["Training (median of 27)", "known", f"{fam_ul:.3f}", f"{fam_dl:.3f}", f"{fam_ratio:.1f}"], "MID"]
    for g in j["per_gen"]:
        rows.append([label(g["scenario"]), "known" if g["scenario"] in known else "new",
                     f"{g['ul']:.3f}", f"{g['dl']:.3f}", f"{g['dl'] / g['ul']:.1f}"])
    note = ("UL$\\to$UL: our UL head (time forecasting only, same band). UL$\\to$DL: the published DL head "
            "(time and frequency). Same model, features and samples; 10 dB SNR. First row: medians over the 27 training "
            "conditions (30 test samples each), including the median ratio; other rows: 100 test samples per scenario.")
    write("table2_error_split", "Error split of CSI-4CAST: time-only (UL$\\to$UL) vs full FDD (UL$\\to$DL) NMSE.",
          "tab:split", "llccc", ["Scenario", "Type", "UL$\\to$UL", "UL$\\to$DL", "Ratio"], rows, note)


def table3():
    ul = {r["cm"] + str(r["ds_ns"]): r["arl_all"] for r in load("week4_stage3_focus_ul.json")["results"]}
    dl = {r["cm"] + str(r["ds_ns"]): r["arl_all"] for r in load("week4_stage3_focus_dl.json")["results"]}
    pil = {r["cm"] + str(r["ds_ns"]): {(x["k"], x["method"]): x["gain_db"] for x in r["runs"]}
           for r in load("week4_fewshot_pilot.json")["results"]}
    pick = {}
    for r in load("week4_ul_picks_reports.json")["results"]:
        k1 = [x for x in r["runs"] if x["k"] == 1]
        pick[r["cm"] + str(r["ds_ns"])] = (next(x["gain_db"] for x in k1 if x["choice"] == "ul_top"),
                                           st.mean(x["gain_db"] for x in k1 if x["choice"].startswith("random")))
    det = load("week5_detect_decompose.json")["detection"]
    extra = [pil[s][(5, "hybrid")] - pil[s][(5, "dl")] for s in ("B100", "A200")]
    rows = [["(a) UL-only adaptation", "adapt the ARL on the UL error",
             f"{sgn(ul['B100']['gain_db'])} / {sgn(ul['A200']['gain_db'])} dB",
             f"oracle {sgn(dl['B100']['final_gain_db'])} / {sgn(dl['A200']['final_gain_db'])} dB",
             "$\\geq +0.5$ dB (B$\\cdot$100)", "fail"],
            ["(b) Hybrid", "UL error added to 5 DL reports",
             f"{sgn(extra[0])} / {sgn(extra[1])} dB extra", f"DL only {sgn(pil['B100'][(5, 'dl')])} / {sgn(pil['A200'][(5, 'dl')])} dB",
             "$\\geq +0.5$ dB extra", "fail"],
            ["(c) UL-chosen report", "report from the largest-UL-error sample",
             " / ".join(sgn(pick[s][0]) for s in ("B100", "A200", "A400")) + " dB",
             "random " + " / ".join(sgn(pick[s][1]) for s in ("B100", "A200", "A400")) + " dB",
             "$\\geq +0.5$ dB over random ($k \\leq 2$), never below the worst random draw", "fail"],
            ["(d) Detection", "feature distance (kNN)", f"AUROC {det['knn']['auroc']:.2f}, caught {100 * det['knn']['caught']:.0f}\\%",
             f"UL error: {det['ul']['auroc']:.2f}, {100 * det['ul']['caught']:.0f}\\%", "AUROC $\\geq 0.8$, caught $\\geq 70$\\%", "fail"]]
    note = ("(a), (b): B$\\cdot$100 / A$\\cdot$200. (c): one report, B$\\cdot$100 / A$\\cdot$200 / A$\\cdot$400, random = mean of 3 draws; "
            "$k$ = 1, 2 and 5 reports were tested. "
            "(d): 1,910 test samples, 595 with DL NMSE $>0.54$; false alarms on training conditions "
            f"{100 * det['knn']['false_alarm_in_dist']:.0f}\\% (kNN). Every rule was fixed before its test.")
    write("table3_free_uplink", "Four pre-registered tests of free uplink signals (gains in dB on held-out samples).",
          "tab:freeul", ">{\\raggedright\\arraybackslash}p{2.9cm}>{\\raggedright\\arraybackslash}p{3.2cm}>{\\raggedright\\arraybackslash}p{3.2cm}>{\\raggedright\\arraybackslash}p{3.2cm}>{\\raggedright\\arraybackslash}p{3.1cm}l",
          ["Test", "Use of the free UL", "Result", "Reference", "Rule (fixed before)", "Verdict"], rows, note, wide=True)


def table4():
    res = load("week4_fewshot_study.json")["results"]
    order = ["A-200-10", "A-400-10", "B-100-10", "A-100-3", "E-100-10", "A-50-10", "A-100-45", "A-30-10"]
    kind = {"A-200-10": "frequency", "A-400-10": "frequency", "B-100-10": "mixed", "A-100-3": "frequency (mild)",
            "E-100-10": "mild", "A-50-10": "mild", "A-100-45": "time", "A-30-10": "known"}
    by = {f"{r['cm']}-{r['ds_ns']}-{r['ms']}": r for r in res}

    def gains(r, k, kd="arl", switch=True):
        return [(x["gain_db"] if (not switch or x["frozen_err_on_reports"] > SWITCH) else 0.0)
                for x in r["runs"] if x["k"] == k and x["kind"] == kd]
    rows = []
    for s in order:
        if s not in by:
            continue
        r = by[s]
        g5 = gains(r, 5)
        rows.append([label(s), kind[s], f"{r['frozen_dl']:.2f}", sgn(st.mean(gains(r, 1))), "\\textbf{" + sgn(st.mean(g5)) + "}",
                     sgn(min(g5)), sgn(st.mean(gains(r, 40))), f"{nmse_after(r, 5):.2f}", sgn(st.mean(gains(r, 5, "full"))),
                     sgn(st.mean(gains(r, 5, switch=False)))])
    note = (f"Mean of 3 random draws of which samples report. Switch: adapt only if the frozen NMSE on the reports exceeds {SWITCH} "
            "(twice the published average). NMSE: frozen model, and after adaptation with 5 reports (with the switch); "
            "for comparison, the median NMSE over the 27 training conditions is 0.17 (Table~\\ref{tab:split}). Whole = all parameters adapted. Last column: without the switch.")
    write("table4_reports", "Repair with $k$ downlink reports, adapting only the ARL (gain in dB on held-out samples, with the switch).",
          "tab:reports", "llcccccccc",
          ["Scenario", "Failure", "NMSE", "$k{=}1$", "$k{=}5$", "Worst @5", "$k{=}40$", "NMSE @5", "Whole @5", "No switch @5"],
          rows, note, wide=True)


def nmse_after(r, k):
    """Mean held-out NMSE after adaptation with k reports, with the switch (switch off = frozen model)."""
    return st.mean(x["final_dl"] if x["frozen_err_on_reports"] > SWITCH else r["frozen_dl"]
                   for x in r["runs"] if x["k"] == k and x["kind"] == "arl")


def table6():
    """Confirmation test (experiment 14): 6 fresh frequency-mapping failures fixed in advance."""
    res = load("week6_confirm_repair.json")["results"]
    rows = []
    for r in res:
        g = lambda k: [x["gain_db"] if x["frozen_err_on_reports"] > SWITCH else 0.0
                       for x in r["runs"] if x["k"] == k and x["kind"] == "arl"]
        g5, g40 = g(5), g(40)
        share = st.mean(g5) / st.mean(g40) if st.mean(g40) > 0 else float("nan")
        rows.append([label(f"{r['cm']}-{r['ds_ns']}-{r['ms']}"), f"{r['frozen_dl']:.2f}", "\\textbf{" + sgn(st.mean(g5)) + "}",
                     sgn(min(g5)), sgn(st.mean(g40)), f"{100 * share:.0f}\\%", f"{nmse_after(r, 5):.2f}", f"{nmse_after(r, 40):.2f}"])
    note = ("Pre-registered test: scenarios (CDL-A, CDL-C at the untrained 200 and 400\\,ns, trained speeds, not used before) and "
            "pass rule fixed before the run. Same method as Table~\\ref{tab:reports}; 3 draws; switch on in all 18 draws. Share = "
            "5-report gain / 40-report gain. Verdict: PASS (6 of 6 reach half, all draws positive). For comparison, the "
            "median NMSE over the 27 training conditions is 0.17.")
    write("table6_confirm", "Confirmation on six fresh frequency-mapping failures (gain in dB with 5 and 40 DL reports, with the switch).",
          "tab:confirm", "lccccccc",
          ["Scenario", "Frozen NMSE", "$k{=}5$", "Worst @5", "$k{=}40$", "Share", "NMSE @5", "NMSE @40"], rows, note, wide=True)


def table5():
    res = load("week5_realistic_reports.json")["results"]
    vs = [("perfect", "Perfect"), ("noisy10", "Noisy"), ("comp32", "Comp.\\ 32"), ("comp16", "Comp.\\ 16")]
    rows = []
    for r in res:
        rows.append([label(r["scenario"])] + [sgn(st.mean(x["gain_db"] for x in r["runs"] if x["variant"] == v)) for v, _ in vs])
    rq = {v: [r["report_quality_db"][v] for r in res if r["scenario"] != "A-30-10" and v in r["report_quality_db"]] for v, _ in vs[1:]}
    rows += ["MID", ["Report NMSE (dB)", "--"] + [f"{st.mean(rq[v]):.1f}".replace("-", "$-$") for v, _ in vs[1:]]]
    note = ("$k=5$ reports, same draws as Table~\\ref{tab:reports}. Noisy: true DL plus estimation noise at 10 dB SNR. "
            "Comp.\\ 32 / 16: only the 32 / 16 strongest of 9,600 angle--delay coefficients per snapshot are kept "
            "(300$\\times$ / 600$\\times$ compression). The switch also sees only these reports; scoring is always against the true DL. "
            "Last row: mean report error against the true DL over A$\\cdot$200, A$\\cdot$400 and B$\\cdot$100.")
    write("table5_realistic", "Repair with realistic downlink reports (gain in dB, with the switch).", "tab:realistic", "lcccc",
          ["Scenario"] + [n for _, n in vs], rows, note)


def table7():
    """Spectral efficiency of the 5-report repair (experiment 15; additional evaluation, not pre-registered)."""
    res = {r["scenario"]: r for r in load("spectral_efficiency_k5.json")["results"]}
    main = ["A-200-10", "A-400-10", "B-100-10", "A-100-3", "E-100-10", "A-50-10", "A-100-45", "A-30-10"]   # Table V order
    fresh = ["C-200-10", "C-400-10", "A-200-1", "A-400-1", "A-200-30", "A-400-30"]                      # Table VI order

    def row(s):
        r = res[s]
        se5 = st.mean(x["se_deployed"] for x in r["runs"])
        nm5 = st.mean(x["final_dl"] if x["switch_on"] else r["frozen_dl"] for x in r["runs"])
        gap = r["se_perfect"] - r["se_frozen"]
        closed = (f"{100 * (se5 - r['se_frozen']) / gap:.0f}\\%".replace("-", "$-$")) if gap > 1e-9 else "--"
        return [label(s), f"{r['frozen_dl']:.2f}", f"{nm5:.2f}", f"{r['se_frozen']:.2f}", "\\textbf{" + f"{se5:.2f}" + "}",
                f"{r['se_perfect']:.2f}", closed]
    rows = [row(s) for s in main if s in res] + ["MID"] + [row(s) for s in fresh if s in res]
    note = ("SE: spectral efficiency of a beamformer pointed along the predicted channel and evaluated on the true one, "
            "at 10\\,dB SNR (the metric of the CSI-4CAST test), averaged over subcarriers, the 4 predicted steps, the held-out "
            "samples and 3 draws. Same adaptations as Tables~\\ref{tab:reports} and~\\ref{tab:confirm} (re-run; their NMSE "
            "reproduced). @5: after 5 reports, with the switch (switch off = frozen model). Perfect: true channel (upper bound). "
            "Gap closed = (SE @5 $-$ frozen SE) / (perfect SE $-$ frozen SE). Below the line: the six fresh scenarios of "
            "Table~\\ref{tab:confirm}. Additional evaluation, not pre-registered.")
    top = ["& \\multicolumn{2}{c}{NMSE} & \\multicolumn{3}{c}{SE (bit/s/Hz)} & \\\\",
           "\\cmidrule(lr){2-3} \\cmidrule(lr){4-6}"]
    write("table7_spectral_efficiency", "Spectral efficiency before and after the repair with five DL reports (with the switch).",
          "tab:se", "lcccccc", ["Scenario", "Frozen", "@5", "Frozen", "@5", "Perfect", "Gap closed"], rows, note, top=top)


if __name__ == "__main__":
    for f in (table0, table1, table2, table3, table4, table5, table6, table7):
        try:
            f()
        except FileNotFoundError as e:
            print("skipped", f.__name__, "- missing input:", e.filename)
