"""
Make the paper figures from the result files (no GPU, seconds).

  python analysis/make_figures.py           -> figures/*.png        (large, for the README / slides / handbook)
  python analysis/make_figures.py --paper   -> figures/paper/*.pdf  (vector, sized for an IEEE two-column paper:
                                               one column = 3.45 in wide, full width = 7.16 in; + 300-dpi PNG copies)

  fig1_delay_spread.png     published results: FDD vs TDD error across delay spread (4 learned models)
  fig2_between_trained.png  published results: error above the worse trained neighbor (200 ns, untrained speeds)
  fig3_reports.png          our study: gain vs number of DL reports, 8 scenarios (no switch)
  fig4_realistic.png        our study: 5-report gain with perfect / noisy / compressed reports
  fig5_error_split.png      our study: UL->UL vs UL->DL error of CSI-4CAST per scenario
Inputs: results/published_generalization_all.csv, results/week4_fewshot_study.json,
        results/week5_realistic_reports.json, results/week5_detect_decompose.json
"""
import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
INK, MUTED, GRID = "#1f2933", "#52606d", "#e3e8ee"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]        # palette checked for colour-blind separation
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#9aa5b1",
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})

# Two styles: S = large PNGs (default), or the paper style set by --paper (see main)
S = dict(paper=False, out=FIG, ext=".png", fs=10, small=8.5, tiny=8, lw=2, ms=4,
         fig1=(10, 6.4), fig1_grid=(2, 2), fig2=(10, 3.9), fig3=(10, 3.9), fig3_grid=(1, 2), fig4=(10, 3.6), fig5=(10, 3.8))
PAPER = dict(paper=True, out=FIG / "paper", ext=".pdf", fs=7.5, small=6.5, tiny=6, lw=1.3, ms=2.8,
             fig1=(7.16, 1.95), fig1_grid=(1, 4), fig2=(3.45, 2.25), fig3=(3.45, 4.1), fig3_grid=(2, 1),
             fig4=(3.45, 2.2), fig5=(7.16, 2.0))


def save(name):
    S["out"].mkdir(parents=True, exist_ok=True)
    plt.savefig(S["out"] / (name + S["ext"]), facecolor="white", bbox_inches="tight" if S["paper"] else None,
                pad_inches=0.02)
    if S["paper"]:                                       # a PNG copy for quick viewing / Word users
        plt.savefig(S["out"] / (name + ".png"), facecolor="white", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close()


def tidy(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig1_fig2():
    d = pd.read_csv(RES / "published_generalization_all.csv")
    DS = [30, 50, 100, 200, 300, 400]
    names = {"MODEL": "CSI-4CAST", "LLM4CP": "LLM4CP", "RNN": "RNN", "STEMGNN": "STEMGNN"}
    sel = d[d.cm.isin(["A", "C", "D"]) & d.ms.isin([1, 10, 30])]
    fig, axs = plt.subplots(*S["fig1_grid"], figsize=S["fig1"], dpi=200, sharex=True, sharey=True, squeeze=False)
    for ax, (m, nm) in zip(axs.flat, names.items()):
        for x in (30, 100, 300):
            ax.axvspan(x - 8, x + 8, color="#eef2f6", zorder=0)
        for sc, col, ls in [("FDD", C[0], "-"), ("TDD", C[1], (0, (4, 3)))]:
            g = sel[(sel.model == m) & (sel.scenario == sc)].groupby("ds_ns")["nmse_mean"]
            med, q1, q3 = g.median().reindex(DS), g.quantile(.25).reindex(DS), g.quantile(.75).reindex(DS)
            ax.fill_between(DS, q1, q3, color=col, alpha=0.13, lw=0)
            ax.plot(DS, med, color=col, lw=S["lw"], ls=ls, marker="o", ms=S["ms"], mfc=("white" if sc == "TDD" else col))
        ax.set_yscale("log"); ax.set_ylim(0.008, 4); ax.set_xticks(DS)
        if S["paper"]:                                   # 50 ns has a point but no label (too close to 30)
            ax.set_xticklabels(["" if v == 50 else str(v) for v in DS], fontsize=S["tiny"])
        ax.set_title(nm, loc="left", fontsize=S["fs"] + 0.5, color=INK); tidy(ax)
    if S["paper"]:                                       # small panels: a legend instead of text labels
        from matplotlib.lines import Line2D
        fig.legend([Line2D([], [], color=C[0], lw=S["lw"]), Line2D([], [], color=C[1], lw=S["lw"], ls=(0, (4, 3)))],
                   ["FDD (UL→DL)", "TDD (time only)"], frameon=False, fontsize=S["small"], loc="upper center",
                   ncol=2, handlelength=2.5, bbox_to_anchor=(0.5, 1.07))
    else:
        axs[0, 0].text(395, 1.9, "FDD\n(UL→DL)", color=INK, fontsize=S["small"], ha="right", va="center")
        axs[0, 0].text(395, 0.03, "TDD\n(time only)", color=INK, fontsize=S["small"], ha="right", va="center")
    for ax in axs[-1]:
        ax.set_xlabel("delay spread (ns)" if S["paper"] else "delay spread (ns)   [grey = trained values]")
    for ax in axs[:, 0]:
        ax.set_ylabel("NMSE (log scale)")
    plt.tight_layout(w_pad=0.6 if S["paper"] else None); save("fig1_delay_spread")

    L = ["MODEL", "LLM4CP", "RNN", "STEMGNN", "CNN"]
    lab = ["CSI-4CAST", "LLM4CP", "RNN", "STEMGNN", "CNN"]

    def bump_ds(m, sc):
        s = d[(d.model == m) & (d.scenario == sc) & d.cm.isin(["A", "C", "D"]) & d.ms.isin([1, 10, 30])]
        g = s.set_index(["cm", "ms", "snr_db", "ds_ns"])["nmse_mean"].unstack()
        return g[200] - np.maximum(g[100], g[300])

    def bump_ms(m, sc):
        s = d[(d.model == m) & (d.scenario == sc) & d.cm.isin(["A", "C", "D"]) & d.ds_ns.isin([30, 100, 300])]
        g = s.set_index(["cm", "ds_ns", "snr_db", "ms"])["nmse_mean"].unstack()
        pairs = [(3, 1, 10), (6, 1, 10), (9, 1, 10), (12, 10, 30), (15, 10, 30), (18, 10, 30), (21, 10, 30),
                 (24, 10, 30), (27, 10, 30)]
        return pd.concat([g[v] - np.maximum(g[lo], g[hi]) for v, lo, hi in pairs])

    fig, ax = plt.subplots(figsize=S["fig2"], dpi=200)
    series = [("FDD at 200 ns", lambda m: bump_ds(m, "FDD"), C[0], -0.22), ("TDD at 200 ns", lambda m: bump_ds(m, "TDD"), C[1], 0.0),
              ("FDD at untrained speeds", lambda m: bump_ms(m, "FDD"), C[2], 0.22)]
    for name, fn, col, off in series:
        for i, m in enumerate(L):
            b = fn(m)
            ax.plot([i + off] * 2, [b.quantile(.25), b.quantile(.75)], color=col, lw=S["lw"] + 0.2, solid_capstyle="round")
            ax.plot(i + off, b.median(), "o", color=col, ms=S["ms"] * 1.75, mec="white", mew=1.0, label=name if i == 0 else None)
            if name == "FDD at 200 ns":
                ax.text(i + off - 0.06, b.median(), f"{b.median():+.2f}", ha="right", va="center", fontsize=S["tiny"], color=INK)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(len(L))); ax.set_xticklabels(lab, fontsize=S["tiny"] if S["paper"] else None)
    ax.set_xlim(-0.95 if S["paper"] else -0.75, len(L) - 0.5)
    ax.set_ylabel("error above the worse trained\nneighbor (NMSE)")
    if S["paper"]:                                       # legend above the plot, so it never covers a bar
        ax.legend(frameon=False, fontsize=S["tiny"], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
                  handletextpad=0.2, columnspacing=0.8)
    else:
        ax.legend(frameon=False, fontsize=S["small"], loc="upper right")
    tidy(ax)
    plt.tight_layout(); save("fig2_between_trained")


def fig3():
    res = json.loads((RES / "week4_fewshot_study.json").read_text())["results"]
    ks = [1, 2, 5, 10, 20, 40]
    curves = {}
    for r in res:
        name = f"{r['cm']}·{r['ds_ns']}" + ("" if r["ms"] == 10 else f" · {r['ms']} m/s")
        curves[name] = [st.mean(x["gain_db"] for x in r["runs"] if x["k"] == k and x["kind"] == "arl") for k in ks]
    left = [n for n in ["A·200", "A·400", "B·100", "A·100 · 3 m/s"] if n in curves]
    right = [n for n in ["A·100 · 45 m/s", "A·30", "A·50", "E·100"] if n in curves]
    fig, axs = plt.subplots(*S["fig3_grid"], figsize=S["fig3"], dpi=200, sharey=True)
    for ax, title, names in [(axs[0], "Frequency-mapping failures", left), (axs[1], "Time failure, mild, or known", right)]:
        ax.axhline(0, color=MUTED, lw=1)
        ends = []
        for i, n in enumerate(names):
            ax.plot(range(len(ks)), curves[n], color=C[i], lw=S["lw"], marker="o", ms=S["ms"])
            ends.append([curves[n][-1], n])
        ends.sort()
        for j in range(1, len(ends)):                      # keep end labels at least 0.45 dB apart
            ends[j][0] = max(ends[j][0], ends[j - 1][0] + 0.45)
        for y, n in ends:
            ax.text(len(ks) - 0.85, y, n + (" (known)" if n == "A·30" else ""), color=INK, fontsize=S["tiny"], va="center")
        ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks); ax.set_xlabel("number of DL reports")
        ax.set_xlim(-0.3, len(ks) + (1.9 if S["paper"] else 1.3))
        ax.set_title(title, loc="left", fontsize=S["fs"] + 0.5, color=INK); tidy(ax)
    if S["paper"]:
        for ax in axs:
            ax.set_ylabel("gain (dB)")
    else:
        axs[0].set_ylabel("gain on held-out samples (dB)\n(mean of 3 draws, no switch)")
    plt.tight_layout(); save("fig3_reports")


def fig4():
    res = json.loads((RES / "week5_realistic_reports.json").read_text())["results"]
    variants = [("perfect", "perfect reports"), ("noisy10", "noisy (10 dB)"), ("comp32", "compressed (32 of 9,600)"),
                ("comp16", "compressed (16 of 9,600)")]
    scen = [r for r in res if r["scenario"] != "A-30-10"]
    fig, ax = plt.subplots(figsize=S["fig4"], dpi=200)
    w = 0.2
    for j, (v, lab) in enumerate(variants):
        vals = [st.mean(x["gain_db"] for x in r["runs"] if x["variant"] == v) for r in scen]
        xs = [i + (j - 1.5) * w for i in range(len(scen))]
        ax.bar(xs, vals, w * 0.92, color=C[j], label=lab)
        if not S["paper"]:                               # exact values are in Table V of the paper
            for x, y in zip(xs, vals):
                ax.text(x, y + 0.06, f"{y:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(scen)))
    ax.set_xticklabels([r["scenario"].rsplit("-", 1)[0].replace("-", "·") + " ns" for r in scen])
    ax.set_ylabel("gain with 5 reports (dB)")
    ax.legend(frameon=False, fontsize=S["small"] if S["paper"] else 8, ncol=2 if S["paper"] else 4, loc="upper center",
              bbox_to_anchor=(0.5, 1.28 if S["paper"] else 1.13)); tidy(ax)
    plt.tight_layout(); save("fig4_realistic")


def fig5():
    j = json.loads((RES / "week5_detect_decompose.json").read_text())
    gen = j["per_gen"]
    fam_ul = st.median(r["ul"] for r in j["per_regular"]); fam_dl = st.median(r["dl"] for r in j["per_regular"])
    def short(spec):                                   # "A-100-45" -> "A·100\n45 m/s"; speed shown only if not 10 m/s
        cm, ds, ms = spec.split("-")
        return f"{cm}·{ds}" + ("" if ms == "10" else f"\n{ms} m/s")
    labels = ["training\n(27, median)"] + [short(g["scenario"]) for g in gen]
    ul = [fam_ul] + [g["ul"] for g in gen]; dl = [fam_dl] + [g["dl"] for g in gen]
    fig, ax = plt.subplots(figsize=S["fig5"], dpi=200)
    x = np.arange(len(labels)); w = 0.38
    ax.bar(x - w / 2, ul, w * 0.92, color=C[1], label="UL→UL (time only, our UL head)")
    ax.bar(x + w / 2, dl, w * 0.92, color=C[0], label="UL→DL (time + frequency, published DL head)")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=S["tiny"] if S["paper"] else 8)
    ax.set_ylabel("NMSE (log scale)"); ax.legend(frameon=False, fontsize=S["small"], loc="upper left"); tidy(ax)
    plt.tight_layout(); save("fig5_error_split")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", action="store_true", help="vector PDFs sized for an IEEE two-column paper")
    if ap.parse_args().paper:
        S.update(PAPER)
        plt.rcParams.update({"font.size": S["fs"], "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                             "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                             "pdf.fonttype": 42})          # embed TrueType fonts (IEEE PDF eXpress likes this)
    for f in (fig1_fig2, fig3, fig4, fig5):
        try:
            f(); print("made", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, "- missing input:", e.filename)
