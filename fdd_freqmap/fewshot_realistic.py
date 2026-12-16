"""
REALISTIC DL REPORTS - does the few-reports fix still work when the reports are noisy or compressed,
as real phones send them?

Same setup as the big study (fdd_freqmap/fewshot_study.py): pool = samples 0-39, held-out = 50-99, k = 5 reports,
3 draws (same seeds -> same reported samples), ARL only, 30 steps, lr 1e-4, switch at 0.54.
Only the REPORTS change. Scoring is always against the TRUE downlink.

Report variants:
  noisy10 : true DL + estimation noise at 10 dB SNR (authors' noise function; report error about -6.5 to -8.3 dB)
  comp32  : compressed: per snapshot, 2-D DFT over (antennas x subcarriers) = angle-delay domain, keep the
            32 strongest of 9,600 coefficients (300x compression; report error about -9 to -14 dB; in the spirit
            of 5G Type-II feedback)
  comp16  : harsh compression, keep 16 of 9,600 (600x; report error about -6 to -10 dB) = stress case
The switch also uses the realistic reports (frozen error measured against the noisy/compressed report).
"Perfect" results are taken from results/week4_fewshot_study.json (identical draws and seeds).

Decision rule (proposed 27 Nov, to be confirmed before the run):
  R1 In the 3 room scenarios (A-200, A-400, B-100), the mean 5-report gain with noisy10 AND with comp32 each keep
     >= 70% of the perfect-report gain (averaged over the 3 scenarios).
  R2 No single draw in those scenarios is negative (never worse than no adaptation).
  R3 The known condition A-30 stays safe (>= -0.3 dB) for every variant.
  comp16 is reported as a harsh stress case (not part of the pass/fail).
"""
import argparse
import copy
import json
import random
import statistics as st
import time

import torch

from fdd_freqmap.common import PROJECT_ROOT, CKPT_DIR, RESULTS_DIR, TwoHead, add_vanilla_noise, load_base_model, load_scenario, nmse_rows, to_sep
from fdd_freqmap.fewshot_study import SWITCH, adapt, db, mean_dl


def compress(dl_c, keep):
    """dl_c: [32, T, 300] complex. Keep the `keep` strongest angle-delay coefficients per snapshot."""
    h = dl_c.permute(1, 0, 2)                                     # [T, 32, 300]
    X = torch.fft.fft2(h)                                         # angle x delay
    flat = X.reshape(X.shape[0], -1)
    idx = flat.abs().topk(keep, dim=1).indices
    mask = torch.zeros_like(flat, dtype=torch.bool).scatter_(1, idx, True)
    Xk = torch.where(mask, flat, torch.zeros_like(flat)).reshape(X.shape)
    return torch.fft.ifft2(Xk).permute(1, 0, 2)                   # back to [32, T, 300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="A-200-10,A-400-10,B-100-10,A-30-10")
    ap.add_argument("--variants", default="noisy10,comp32,comp16")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--out", default="week5_realistic_reports.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tiny", action="store_true", help="testing only")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t_start = time.time()
    n_pool, n_skip, n_ho = (6, 0, 2) if a.tiny else (40, 10, 50)
    variants = a.variants.split(",")

    two = TwoHead(load_base_model(dev)).to(dev).eval()
    pristine = copy.deepcopy(two.m.state_dict())
    named = dict(two.m.named_parameters())
    arl = [named[n] for n in named if n.startswith("arl.")]
    perfect = {}
    pf = RESULTS_DIR / "week4_fewshot_study.json"
    if pf.exists():
        for r in json.loads(pf.read_text())["results"]:
            for x in r["runs"]:
                if x["k"] == a.k and x["kind"] == "arl":
                    perfect[(f"{r['cm']}-{r['ds_ns']}-{r['ms']}", x["draw"])] = x

    results = []
    for spec in a.only.split(","):
        cm, ds, ms = spec.split("-")
        hist, dl, _ = load_scenario(cm, int(ds), int(ms), "gen", 0, n_pool + n_skip + n_ho)
        noisy_in = add_vanilla_noise(hist, a.snr, seed=4321)                 # same model input as the study
        xs = [to_sep(noisy_in[i:i + 1]).to(dev) for i in range(len(noisy_in))]
        dls = [to_sep(dl[i:i + 1]).to(dev) for i in range(len(dl))]
        ho = slice(n_pool + n_skip, None)
        reports = {"noisy10": add_vanilla_noise(dl, 10.0, seed=9876)}
        for v in variants:
            if v.startswith("comp"):
                keep = int(v[4:])
                reports[v] = torch.stack([compress(dl[i], keep) for i in range(len(dl))])
        two.m.load_state_dict(pristine)
        frozen = mean_dl(two, xs[ho], dls[ho])
        row = {"scenario": spec, "frozen_dl": frozen, "report_quality_db": {}, "runs": []}
        for v in variants:
            rq = st.mean(float(nmse_rows(to_sep(reports[v][i:i + 1]), to_sep(dl[i:i + 1])).mean()) for i in range(n_pool))
            row["report_quality_db"][v] = db(rq)
        print(f"\n[{spec}] frozen held-out DL {frozen:.4f} | report error vs truth: " +
              ", ".join(f"{v} {row['report_quality_db'][v]:+.1f} dB" for v in variants), flush=True)
        for d in range(a.draws):
            order = list(range(n_pool))
            random.Random(100 + d).shuffle(order)
            labelled = order[:min(a.k, n_pool)]
            pf_run = perfect.get((spec, d))
            if pf_run:
                pg = pf_run["gain_db"] if pf_run["frozen_err_on_reports"] > SWITCH else 0.0
                row["runs"].append({"draw": d, "variant": "perfect", "gain_db": pg, "switch_on": pf_run["frozen_err_on_reports"] > SWITCH,
                                    "gain_always_db": pf_run["gain_db"]})
                print(f"  draw {d} perfect : gain {pg:+.2f} dB (from the big study)", flush=True)
            for v in variants:
                rep = [to_sep(reports[v][i:i + 1]).to(dev) for i in range(len(dl))]
                two.m.load_state_dict(pristine)
                rep_err = mean_dl(two, [xs[i] for i in labelled], [rep[i] for i in labelled])
                on = rep_err > SWITCH
                t0 = time.time()
                adapt(two, pristine, arl, 1e-4, xs, rep, labelled, len(labelled), a.steps, a.chunk)
                g_always = db(frozen) - db(mean_dl(two, xs[ho], dls[ho]))
                g = g_always if on else 0.0
                row["runs"].append({"draw": d, "variant": v, "gain_db": g, "gain_always_db": g_always, "switch_on": on,
                                    "frozen_err_on_reports": rep_err})
                print(f"  draw {d} {v:8s}: gain {g:+.2f} dB (switch {'ON ' if on else 'off'}, err on reports {rep_err:.2f}; "
                      f"always-adapt {g_always:+.2f}) ({time.time() - t0:.0f} s)", flush=True)
        two.m.load_state_dict(pristine)
        results.append(row)
        (RESULTS_DIR / a.out).write_text(json.dumps({"settings": vars(a), "results": results}, indent=2))

    # ---------------- verdict
    room = ["A-200-10", "A-400-10", "B-100-10"]
    lines = ["", "REALISTIC REPORTS - VERDICT (k = %d, with switch)" % a.k, "=" * 60]
    mean = lambda spec, v: st.mean(x["gain_db"] for r in results if r["scenario"] == spec for x in r["runs"] if x["variant"] == v)
    for r in results:
        cells = [f"{v} {mean(r['scenario'], v):+.2f}" for v in ["perfect"] + variants
                 if any(x["variant"] == v for x in r["runs"])]
        lines.append(f"{r['scenario']:<10} " + " | ".join(cells))
    keep = {}
    for v in ["noisy10", "comp32"]:
        if v in variants and all(any(x["variant"] == "perfect" for x in r["runs"]) for r in results if r["scenario"] in room):
            pv = st.mean(mean(s, "perfect") for s in room if any(r["scenario"] == s for r in results))
            rv = st.mean(mean(s, v) for s in room if any(r["scenario"] == s for r in results))
            keep[v] = rv / pv if pv > 0 else float("nan")
    r1 = bool(keep) and all(x >= 0.7 for x in keep.values())
    neg = [x["gain_db"] for r in results if r["scenario"] in room for x in r["runs"] if x["variant"] in ("noisy10", "comp32")]
    r2 = bool(neg) and min(neg) >= 0
    ctl = [x["gain_db"] for r in results if r["scenario"] == "A-30-10" for x in r["runs"] if x["variant"] != "perfect"]
    ctl_means = {v: mean("A-30-10", v) for v in variants} if any(r["scenario"] == "A-30-10" for r in results) else {}
    r3 = bool(ctl_means) and all(m >= -0.3 for m in ctl_means.values())
    lines += ["",
              f"R1 keeps >= 70% of perfect gain : {'PASS' if r1 else 'FAIL'}  (" +
              ", ".join(f"{v} {100 * x:.0f}%" for v, x in keep.items()) + ")",
              f"R2 never worse than no adaptation: {'PASS' if r2 else 'FAIL'}  (worst draw {min(neg) if neg else float('nan'):+.2f} dB)",
              f"R3 known condition safe          : {'PASS' if r3 else 'FAIL'}  (" +
              ", ".join(f"{v} {m:+.2f}" for v, m in ctl_means.items()) + ")",
              f"total {(time.time() - t_start) / 60:.1f} min"]
    text = "\n".join(lines)
    print(text)
    (RESULTS_DIR / "VERDICT_realistic.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
