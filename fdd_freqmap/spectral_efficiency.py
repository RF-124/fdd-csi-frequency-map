"""
SPECTRAL EFFICIENCY OF THE 5-REPORT REPAIR (experiment 15) - an ADDITIONAL evaluation, NOT pre-registered.
Added on 18 Dec 2026, after the paper's results, to ask whether the partial NMSE repair matters for the link.

For the scenarios of the main study (experiment 12) and the confirmation (experiment 14), it redoes exactly the
recorded k = 5 ARL adaptations (same data, same noise seed, same report samples per draw, same recipe and code:
fdd_freqmap/fewshot_study.py) and computes, on the same held-out samples 50-99, the spectral efficiency (SE) with
the authors' own metric (src/cp/loss/loss.py, SELoss(SNR=10), on the denormalised channels as in their test):
    SE = log2(1 + |h^H h_hat|^2 / (||h_hat||^2 sigma^2)), averaged over subcarriers, the 4 predicted steps and samples,
i.e. the rate of a beamformer pointed along the predicted channel h_hat, evaluated on the true channel h.
Reported per scenario:
    SE with perfect CSI (h_hat = h; upper bound), SE of the frozen model, SE after 5 reports
    (with the switch: if the frozen NMSE on the reports is <= 0.54 the deployed model stays frozen;
     "always adapt" is recorded too).
Reproduction check: the re-run held-out NMSE (frozen and after adaptation) is compared with the stored values;
the run stops if the report samples differ or the NMSE differs by more than the tolerance.

  python experiments/15_spectral_efficiency.py                  run (GPU, about 1.5 h for 14 scenarios) + summary
  python experiments/15_spectral_efficiency.py --summary-only   summary from the stored results (CPU, seconds)
Output: results/spectral_efficiency_k5.json
"""
import argparse
import copy
import json
import math
import random
import statistics as st
import time

import torch

from fdd_freqmap.common import RESULTS_DIR, TwoHead, add_vanilla_noise, load_base_model, load_scenario, nmse_rows, to_sep
from fdd_freqmap.fewshot_study import SWITCH, adapt, db
from src.cp.loss.loss import SELoss  # noqa: E402  (the authors' SE metric; common.py has put their repo on the path)
from src.utils.norm_utils import denormalize_output  # noqa: E402

MAIN = "A-200-10,A-400-10,B-100-10,A-100-45,A-30-10,A-50-10,A-100-3,E-100-10"   # main study (experiment 12)
FRESH = "C-200-10,C-400-10,A-200-1,A-400-1,A-200-30,A-400-30"                   # confirmation (experiment 14)
ORDER = ",".join(MAIN.split(",")[:5] + FRESH.split(",") + MAIN.split(",")[5:])  # large failures first
SOURCES = ["week4_fewshot_study.json", "week6_confirm_repair.json"]
OUT = "spectral_efficiency_k5.json"


def recorded(spec):
    """The stored run of this scenario (from experiment 12 or 14)."""
    for f in SOURCES:
        p = RESULTS_DIR / f
        if p.exists():
            for r in json.loads(p.read_text())["results"]:
                if f"{r['cm']}-{r['ds_ns']}-{r['ms']}" == spec:
                    return f, r
    return None, None


def evaluate(two, xs, ys, se_fn):
    """Held-out NMSE (as in fewshot_study.mean_dl), SE with the prediction, SE with perfect CSI."""
    nm, se, se0 = [], [], []
    with torch.no_grad():
        for x, y in zip(xs, ys):
            dl, _ = two(x)
            nm.append(float(nmse_rows(dl, y).mean()))
            p, t = denormalize_output(dl, y, is_U2D=True)
            s, s0 = se_fn(p, t, by_step=True)
            se.append(float(s.mean()))
            se0.append(float(s0.mean()))
    return st.mean(nm), st.mean(se), st.mean(se0)


def summary(path=None):
    src = path or RESULTS_DIR / OUT
    res = json.loads(src.read_text())["results"]
    lines = ["SPECTRAL EFFICIENCY OF THE 5-REPORT REPAIR (additional evaluation, not pre-registered)",
             "=" * 92,
             "SE in bit/s/Hz on held-out samples 50-99 (SELoss, SNR 10 dB), mean of the draws. 'SE@5' = deployed model",
             f"with the switch (adapt only if the frozen NMSE on the 5 reports > {SWITCH}). Gap closed = (SE@5 - frozen) / "
             "(perfect - frozen).", "",
             f"{'scenario':<11}{'NMSE':>7}{'NMSE@5':>8}{'SE perfect':>11}{'SE frozen':>10}{'SE@5':>7}{'gain':>7}"
             f"{'gap closed':>11}{'SE@5 no sw.':>12}{'switch on':>10}{'max NMSE diff':>15}"]
    for r in res:
        runs = r["runs"]
        on = [x["switch_on"] for x in runs]
        se5 = st.mean(x["se_deployed"] for x in runs)
        nm5 = st.mean(x["final_dl"] if x["switch_on"] else r["frozen_dl"] for x in runs)
        se5_always = st.mean(x["se_adapted"] for x in runs)
        gap = r["se_perfect"] - r["se_frozen"]
        closed = (se5 - r["se_frozen"]) / gap if gap > 1e-9 else float("nan")
        diffs = [x["final_dl_rel_diff"] for x in runs if x.get("final_dl_rel_diff") is not None]
        lines.append(f"{r['scenario']:<11}{r['frozen_dl']:>7.2f}{nm5:>8.2f}{r['se_perfect']:>11.3f}{r['se_frozen']:>10.3f}"
                     f"{se5:>7.3f}{se5 - r['se_frozen']:>+7.3f}{100 * closed:>10.0f}%{se5_always:>12.3f}"
                     f"{sum(on):>7d}/{len(on)}{(100 * max(diffs) if diffs else float('nan')):>14.2f}%")
    text = "\n".join(lines) + "\n"
    print(text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=ORDER)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--tol", type=float, default=0.02, help="max relative NMSE difference vs the stored run")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tiny", action="store_true", help="testing only (no reproduction check)")
    a = ap.parse_args()
    out = RESULTS_DIR / a.out
    if a.summary_only:
        summary(out)
        return
    dev = torch.device(a.device)
    t_start = time.time()
    n_pool, n_skip, n_ho = (6, 0, 2) if a.tiny else (40, 10, 50)
    se_fn = SELoss(SNR=10).to(dev)

    two = TwoHead(load_base_model(dev)).to(dev).eval()
    pristine = copy.deepcopy(two.m.state_dict())
    named = dict(two.m.named_parameters())
    arl = [named[n] for n in named if n.startswith("arl.")]

    results = json.loads(out.read_text())["results"] if out.exists() else []
    done = {r["scenario"] for r in results}
    if done:
        print(f"resuming: already done {sorted(done)}", flush=True)

    for spec in a.only.split(","):
        if spec in done:
            continue
        cm, ds, ms = spec.split("-")
        ds, ms = int(ds), int(ms)
        src, rec = (None, None) if a.tiny else recorded(spec)
        if not a.tiny and rec is None:
            raise SystemExit(f"STOP: no stored run for {spec} in {SOURCES}")
        t_sc = time.time()
        hist, dl, _ = load_scenario(cm, ds, ms, "gen", 0, n_pool + n_skip + n_ho)
        noisy = add_vanilla_noise(hist, a.snr, seed=4321)                  # same noise as experiments 12 and 14
        xs = [to_sep(noisy[i:i + 1]).to(dev) for i in range(len(noisy))]
        dls = [to_sep(dl[i:i + 1]).to(dev) for i in range(len(dl))]
        ho = slice(n_pool + n_skip, None)
        two.m.load_state_dict(pristine)
        frozen, se_frozen, se_perfect = evaluate(two, xs[ho], dls[ho], se_fn)
        row = {"scenario": spec, "cm": cm, "ds_ns": ds, "ms": ms, "source": src, "frozen_dl": frozen,
               "se_frozen": se_frozen, "se_perfect": se_perfect, "runs": []}
        if rec is not None:
            row["frozen_dl_stored"] = rec["frozen_dl"]
            rel = abs(frozen - rec["frozen_dl"]) / rec["frozen_dl"]
            if rel > a.tol:
                raise SystemExit(f"STOP: frozen NMSE {frozen:.4f} differs from the stored {rec['frozen_dl']:.4f}")
        print(f"\n[{spec}] frozen NMSE {frozen:.4f} | SE frozen {se_frozen:.3f}, perfect CSI {se_perfect:.3f} bit/s/Hz",
              flush=True)
        for d in range(a.draws):
            t0 = time.time()
            order = list(range(n_pool))
            random.Random(100 + d).shuffle(order)                          # same draws as experiments 12 and 14
            labelled = order[:min(a.k, n_pool)]
            stored = None
            if rec is not None:
                stored = next((x for x in rec["runs"] if x["k"] == a.k and x["kind"] == "arl" and x["draw"] == d), None)
                if stored is None or stored["labelled"] != labelled:
                    raise SystemExit(f"STOP: report samples of draw {d} do not match the stored run of {spec}")
            two.m.load_state_dict(pristine)
            rep_err = evaluate(two, [xs[i] for i in labelled], [dls[i] for i in labelled], se_fn)[0]
            adapt(two, pristine, arl, 1e-4, xs, dls, labelled, len(labelled), a.steps, a.chunk)
            final, se_adapted, _ = evaluate(two, xs[ho], dls[ho], se_fn)
            on = rep_err > SWITCH
            run = {"draw": d, "k": a.k, "labelled": labelled, "frozen_err_on_reports": rep_err, "switch_on": on,
                   "frozen_err_on_reports_stored": stored["frozen_err_on_reports"] if stored else None,
                   "final_dl": final, "gain_db": db(frozen) - db(final), "se_adapted": se_adapted,
                   "se_deployed": se_adapted if on else se_frozen}
            if stored is not None:
                run["final_dl_stored"] = stored["final_dl"]
                run["final_dl_rel_diff"] = abs(final - stored["final_dl"]) / stored["final_dl"]
                if run["final_dl_rel_diff"] > a.tol:
                    raise SystemExit(f"STOP: draw {d} of {spec}: NMSE after adaptation {final:.4f} differs from the "
                                     f"stored {stored['final_dl']:.4f} (more than {100 * a.tol:.0f} %)")
            row["runs"].append(run)
            print(f"  draw {d}: NMSE {final:.4f}" + (f" (stored {stored['final_dl']:.4f})" if stored else "") +
                  f" | SE {se_adapted:.3f} | switch {'on' if on else 'off'} ({time.time() - t0:.0f} s)", flush=True)
        two.m.load_state_dict(pristine)
        results = [r for r in results if r["scenario"] != spec] + [row]
        out.write_text(json.dumps({"settings": vars(a), "results": results}, indent=2))
        print(f"  saved after {spec} ({(time.time() - t_sc) / 60:.1f} min)", flush=True)

    summary(out)
    print(f"saved {out} | total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
