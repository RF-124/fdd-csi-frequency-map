"""
STAGE 3 - the real thing: adapt the model using ONLY the free uplink error, measure the downlink.

For each scenario (the 11 Gate A scenarios):
  samples  0-39 : adaptation set   - the model is updated on the UPLINK error of these samples
  samples 40-49 : UL check set     - the UPLINK error here decides when to stop (label-free)
  samples 50-99 : held-out set     - DOWNLINK error measured here (never used for any decision)
Only the chosen subset (the ARL) changes. The UL head itself stays FROZEN: otherwise the head could
absorb the error without changing the shared features, and the DL would learn nothing.

Label-free stopping rule + safety brake: evaluate every 5 steps; the reported model is the step with
the lowest UL-check error, INCLUDING step 0 (the unchanged model). If the uplink never improves, the
model stays as it was. All of this uses uplink data only, so it is available in a real deployment.

Also recorded, for reference only (not usable in deployment): the DL error at every evaluated step,
so we can see the best step in hindsight and compare with the Gate B oracle.

--signal dl reproduces the Gate B oracle on the same splits (sanity check / ceiling).
--target-snr X adds measurement noise (X dB) to the future UL used for adapting and stopping, as a real
base station would measure it. The held-out DL used for scoring always stays clean (true quality).

Decision rule (pre-registered, arl_all, DL gain on held-out samples at the UL-selected step):
  SUCCESS : >= +1 dB in both A-400 and B-100 (the scenarios where the oracle found > 2 dB),
            AND median over the 11 scenarios >= 0 dB, AND no scenario below -0.5 dB.
  STRONG  : SUCCESS and >= 30% of the oracle gain (in dB) in A-400 and B-100.
  FAIL    : < +0.5 dB in both A-400 and B-100, OR any scenario below -1 dB.
  Otherwise: PARTIAL (report honestly, then study why).
"""
import argparse
import copy
import json
import math
import random
import time

import torch

from fdd_freqmap.common import (PROJECT_ROOT, CKPT_DIR, RESULTS_DIR, TwoHead, add_vanilla_noise, chunked_loss_grads, load_base_model,
                        load_scenario, nmse_rows, to_sep)

SCENARIOS = [("A", 30, 10), ("A", 50, 10), ("A", 100, 10), ("A", 200, 10), ("A", 300, 10),
             ("A", 400, 10), ("A", 100, 3), ("A", 100, 30), ("A", 100, 45), ("B", 100, 10),
             ("E", 100, 10)]
LR = {"arl_norms": 1e-3, "arl_all": 1e-4}


def subsets_of(two):
    named = dict(two.m.named_parameters())
    return named, {"arl_norms": [n for n in named if n.startswith("arl.") and "layernorm" in n],
                   "arl_all": [n for n in named if n.startswith("arl.")]}


def mean_nmse(two, xs, ys, which):
    tot = 0.0
    with torch.no_grad():
        for x, y in zip(xs, ys):
            dl, ul = two(x)
            tot += float(nmse_rows(dl if which == "dl" else ul, y).mean())
    return tot / len(xs)


def db(x):
    return 10 * math.log10(max(x, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signal", default="ul", choices=["ul", "dl"])
    ap.add_argument("--ckpt", default="ul_head_all27.pt", help="UL head file in checkpoints/")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--target-snr", type=float, default=None, help="noise on the measured future UL (dB)")
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--scenarios", type=int, default=len(SCENARIOS))
    ap.add_argument("--only", default=None, help="e.g. B-100-10,A-200-10 (overrides --scenarios)")
    ap.add_argument("--subsets", default="arl_all,arl_norms")
    ap.add_argument("--out", default=None, help="result file name in results/")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="testing only: 4/2/2 samples")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t_start = time.time()
    n_ad, n_chk, n_ho = (4, 2, 2) if a.tiny else (40, 10, 50)

    two = TwoHead(load_base_model(dev)).to(dev).eval()
    ckpt = CKPT_DIR / a.ckpt
    two.ul_head.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
    for p in two.ul_head.parameters():
        p.requires_grad_(False)
    print(f"UL head: {ckpt} | signal: {a.signal.upper()}", flush=True)
    pristine = copy.deepcopy(two.m.state_dict())
    named, subsets = subsets_of(two)
    chosen = a.subsets.split(",")

    results = []
    todo = SCENARIOS[:a.scenarios]
    if a.only:
        want = [tuple(x.split("-")) for x in a.only.split(",")]
        todo = [(cm, int(ds), int(ms)) for cm, ds, ms in want]
    for cm, ds, ms in todo:
        hist, dl, ul = load_scenario(cm, ds, ms, "gen", 0, n_ad + n_chk + n_ho)
        noisy = add_vanilla_noise(hist, a.snr, seed=4321)            # same noise as Gate B
        xs = [to_sep(noisy[i:i + 1]).to(dev) for i in range(len(noisy))]
        dls = [to_sep(dl[i:i + 1]).to(dev) for i in range(len(dl))]
        if a.target_snr is not None:                                  # measured (noisy) future UL
            ul = add_vanilla_noise(ul, a.target_snr, seed=8765)
        uls = [to_sep(ul[i:i + 1]).to(dev) for i in range(len(ul))]
        ad = range(0, n_ad)
        chk = slice(n_ad, n_ad + n_chk)
        ho = slice(n_ad + n_chk, None)
        two.m.load_state_dict(pristine)
        frozen_dl = mean_nmse(two, xs[ho], dls[ho], "dl")
        frozen_chk = mean_nmse(two, xs[chk], uls[chk], "ul")
        row = {"cm": cm, "ds_ns": ds, "ms": ms, "frozen_dl": frozen_dl, "frozen_ul_check": frozen_chk}
        print(f"\ncm_{cm} ds {ds} ns ms {ms}: frozen held-out DL {frozen_dl:.4f} ({db(frozen_dl):+.2f} dB), "
              f"UL check {frozen_chk:.4f}", flush=True)
        for k in chosen:
            t0 = time.time()
            two.m.load_state_dict(pristine)
            for p in two.m.parameters():
                p.requires_grad_(False)
            params = [named[n] for n in subsets[k]]
            for p in params:
                p.requires_grad_(True)
            opt = torch.optim.Adam(params, lr=LR[k])
            rng = random.Random(7)
            traj = [(0, frozen_chk, frozen_dl)]                       # (step, UL check, held-out DL)
            targets = uls if a.signal == "ul" else dls
            for step in range(1, a.steps + 1):
                idx = rng.sample(list(ad), a.batch)
                grads = [torch.zeros_like(p) for p in params]
                for i in idx:
                    _, g = chunked_loss_grads(two, xs[i], targets[i], a.signal, params, a.chunk)
                    for acc, gi in zip(grads, g):
                        acc += gi / a.batch
                for p, g in zip(params, grads):
                    p.grad = g
                opt.step()
                opt.zero_grad(set_to_none=True)
                if step % a.eval_every == 0:
                    traj.append((step, mean_nmse(two, xs[chk], uls[chk], "ul"),
                                 mean_nmse(two, xs[ho], dls[ho], "dl")))
            for p in params:
                p.requires_grad_(False)
            sel = min(traj, key=lambda t: t[1])                          # label-free choice
            hind = min(traj, key=lambda t: t[2])                         # hindsight (reference only)
            row[k] = {"selected_step": sel[0], "selected_dl": sel[2], "gain_db": db(frozen_dl) - db(sel[2]),
                      "hindsight_step": hind[0], "hindsight_gain_db": db(frozen_dl) - db(hind[2]),
                      "final_gain_db": db(frozen_dl) - db(traj[-1][2]),
                      "ul_check_gain_db": db(frozen_chk) - db(sel[1]), "traj": traj}
            r = row[k]
            print(f"  {k:9s} UL-selected step {r['selected_step']:3d}: DL gain {r['gain_db']:+.2f} dB "
                  f"(UL check {r['ul_check_gain_db']:+.2f} dB) | hindsight best {r['hindsight_gain_db']:+.2f} dB "
                  f"@ {r['hindsight_step']} | after {a.steps} steps {r['final_gain_db']:+.2f} dB "
                  f"({time.time() - t0:.0f} s)", flush=True)
        results.append(row)
        if dev.type == "cuda" and len(results) == 1:
            print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

    two.m.load_state_dict(pristine)
    print("\nSUMMARY - DL gain (dB) on held-out samples at the UL-selected step:")
    for r in results:
        print(f"  cm_{r['cm']} ds {r['ds_ns']:3d} ms {r['ms']:2d}: " +
              "  ".join(f"{k} {r[k]['gain_db']:+.2f}" for k in chosen))
    summary = {"settings": vars(a), "lr": LR, "splits": [n_ad, n_chk, n_ho], "results": results,
               "minutes": round((time.time() - t_start) / 60, 1)}
    if not a.dry_run:
        tag = "" if a.target_snr is None else f"_ulsnr{a.target_snr:g}"
        out = RESULTS_DIR / (a.out or f"week4_stage3_{a.signal}{tag}.json")
        out.write_text(json.dumps(summary, indent=2))
        print(f"saved {out}")
    print(f"total {summary['minutes']} min")


if __name__ == "__main__":
    main()
