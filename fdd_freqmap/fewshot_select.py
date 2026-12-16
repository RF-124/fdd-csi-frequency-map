"""
UL PICKS THE REPORTS - can the free uplink tell us WHICH samples to request DL reports for?

Idea: the free UL cannot adapt the model by itself, but its error is known for every recent sample.
Samples where the model's UL prediction is worst may be the most informative ones to ask a DL report for.

Per scenario: pool = samples 0-39 (UL known for all), held-out = samples 50-99.
For k in {1, 2, 5}: adapt the ARL with the DL reports of k pool samples, chosen by
   random   : 3 random draws (the baseline)
   ul_top   : the k samples with the LARGEST UL prediction error of the frozen model (label-free choice)
Same fixed recipe as the pilot: 30 steps, lr 1e-4, batch min(4, k). Score = held-out DL gain (dB).
Also logged (diagnostic only): rank correlation between per-sample UL error and DL error in the pool.

Decision rule (pre-registered): UL-picked reports beat the MEAN of the random draws by >= 0.5 dB at k=1 or
k=2 in at least 2 of the 3 scenarios, and are never below the WORST random draw at any k.
"""
import argparse
import copy
import json
import math
import random
import statistics as st
import time

import torch

from fdd_freqmap.common import PROJECT_ROOT, CKPT_DIR, RESULTS_DIR, TwoHead, add_vanilla_noise, load_base_model, load_scenario, nmse_rows, to_sep
from fdd_freqmap.fewshot_study import adapt, db, mean_dl


def spearman(x, y):
    rank = lambda v: {i: r for r, i in enumerate(sorted(range(len(v)), key=lambda j: v[j]))}
    rx, ry = rank(x), rank(y)
    n = len(x)
    return 1 - 6 * sum((rx[i] - ry[i]) ** 2 for i in range(n)) / (n * (n * n - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="B-100-10,A-200-10,A-400-10")
    ap.add_argument("--ks", default="1,2,5")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--ckpt", default="ul_head_all27.pt")
    ap.add_argument("--out", default="week4_ul_picks_reports.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tiny", action="store_true", help="testing only")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t_start = time.time()
    n_pool, n_skip, n_ho = (6, 0, 2) if a.tiny else (40, 10, 50)
    ks = [int(k) for k in a.ks.split(",")]

    two = TwoHead(load_base_model(dev)).to(dev).eval()
    two.ul_head.load_state_dict(torch.load(CKPT_DIR / a.ckpt, map_location=dev,
                                           weights_only=True))
    pristine = copy.deepcopy(two.m.state_dict())
    named = dict(two.m.named_parameters())
    arl = [named[n] for n in named if n.startswith("arl.")]

    results = []
    for spec in a.only.split(","):
        cm, ds, ms = spec.split("-")
        ds, ms = int(ds), int(ms)
        hist, dl, ul = load_scenario(cm, ds, ms, "gen", 0, n_pool + n_skip + n_ho)
        noisy = add_vanilla_noise(hist, a.snr, seed=4321)
        xs = [to_sep(noisy[i:i + 1]).to(dev) for i in range(len(noisy))]
        dls = [to_sep(dl[i:i + 1]).to(dev) for i in range(len(dl))]
        uls = [to_sep(ul[i:i + 1]).to(dev) for i in range(len(ul))]
        ho = slice(n_pool + n_skip, None)
        two.m.load_state_dict(pristine)
        frozen = mean_dl(two, xs[ho], dls[ho])
        ul_err, dl_err = [], []
        with torch.no_grad():
            for i in range(n_pool):
                p_dl, p_ul = two(xs[i])
                ul_err.append(float(nmse_rows(p_ul, uls[i]).mean()))
                dl_err.append(float(nmse_rows(p_dl, dls[i]).mean()))   # diagnostic only, never used to choose
        top = sorted(range(n_pool), key=lambda i: -ul_err[i])
        rho = spearman(ul_err, dl_err)
        row = {"cm": cm, "ds_ns": ds, "ms": ms, "frozen_dl": frozen, "rank_corr_ul_dl": rho, "runs": []}
        print(f"\n[{spec}] frozen held-out DL {frozen:.4f} | pool rank corr (UL error vs DL error) {rho:+.2f}",
              flush=True)
        for k in ks:
            choices = [("ul_top", top[:k])]
            for d in range(a.draws):
                order = list(range(n_pool))
                random.Random(100 + d).shuffle(order)                   # same draws as the study
                choices.append((f"random{d}", order[:k]))
            for name, labelled in choices:
                t0 = time.time()
                adapt(two, pristine, arl, 1e-4, xs, dls, labelled, len(labelled), a.steps, a.chunk)
                g = db(frozen) - db(mean_dl(two, xs[ho], dls[ho]))
                row["runs"].append({"k": k, "choice": name, "labelled": labelled, "gain_db": g})
                print(f"  k={k} {name:8s}: gain {g:+.2f} dB  ({time.time() - t0:.0f} s)", flush=True)
            rnd = [x["gain_db"] for x in row["runs"] if x["k"] == k and x["choice"].startswith("random")]
            ult = [x["gain_db"] for x in row["runs"] if x["k"] == k and x["choice"] == "ul_top"][0]
            print(f"  k={k}: UL-picked {ult:+.2f} vs random mean {st.mean(rnd):+.2f} (worst {min(rnd):+.2f}, "
                  f"best {max(rnd):+.2f})", flush=True)
        two.m.load_state_dict(pristine)
        results.append(row)
        (RESULTS_DIR / a.out).write_text(json.dumps({"settings": vars(a), "results": results}, indent=2))

    print("\nSUMMARY (held-out DL gain, dB): UL-picked vs mean of random draws")
    wins = 0
    never_below = True
    for r in results:
        cells, win = [], False
        for k in ks:
            rnd = [x["gain_db"] for x in r["runs"] if x["k"] == k and x["choice"].startswith("random")]
            ult = [x["gain_db"] for x in r["runs"] if x["k"] == k and x["choice"] == "ul_top"][0]
            cells.append(f"k={k}: {ult:+.2f} vs {st.mean(rnd):+.2f}")
            if k in (1, 2) and ult - st.mean(rnd) >= 0.5:
                win = True
            if ult < min(rnd):
                never_below = False
        wins += win
        print(f"  {r['cm']}-{r['ds_ns']}-{r['ms']} (corr {r['rank_corr_ul_dl']:+.2f}): " + " | ".join(cells))
    ok = wins >= 2 and never_below
    print(f"\nRULE: wins at k=1/2 in {wins} of {len(results)} scenarios (need >= 2); never below worst random: "
          f"{never_below} -> {'PASS: the UL is useful for choosing reports' if ok else 'FAIL'}")
    print(f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
