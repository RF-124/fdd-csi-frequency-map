"""
FEW-SHOT PILOT - how many DL reports does it take, and does the free UL reduce that number?

Setting (per scenario, unseen conditions):
  samples  0-39 : adaptation pool. The future UL of ALL 40 is available for free.
                  Only k of them also come with a DOWNLINK report (true DL) = the "labels".
  samples 50-99 : held-out, DL error measured here only.
Methods (only the whole ARL is adapted; the UL head stays frozen):
  dl     : Adam on the DL error of the k labelled samples              (plain few-shot fine-tuning)
  hybrid : Adam on [DL error of the k labelled] + LAMBDA x [UL error of all 40] (our idea)
Fixed recipe for every k (decided in advance, never tuned on held-out data): 30 steps, lr 1e-4,
DL batch = min(4, k), UL batch = 4, LAMBDA = 1. The SAME labelled samples are used by both methods.

Decision rule (pre-registered; primary number = held-out DL gain after the fixed 30 steps):
  (1) FEW REPORTS RECOVER THE PRIZE: dl with k=5 reaches >= 50% of the 40-label oracle gain
      (Stage 3: B-100 +2.32 dB, A-200 +7.18 dB) in both scenarios.
  (2) FREE UL SAVES REPORTS: hybrid beats dl by >= 0.5 dB at k=1 or at k=5, in both scenarios.
  Both -> promising paper direction. Only (1) -> close to known work (Yang et al. 2020).
  (2) fails -> the UL adds nothing to few-shot adaptation.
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


def mean_dl(two, xs, ys):
    tot = 0.0
    with torch.no_grad():
        for x, y in zip(xs, ys):
            dl, _ = two(x)
            tot += float(nmse_rows(dl, y).mean())
    return tot / len(xs)


def db(x):
    return 10 * math.log10(max(x, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="B-100-10,A-200-10")
    ap.add_argument("--ks", default="1,5,20")
    ap.add_argument("--methods", default="dl,hybrid")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--draw-seed", type=int, default=11)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--ckpt", default="ul_head_all27.pt")
    ap.add_argument("--out", default="week4_fewshot_pilot.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tiny", action="store_true", help="testing only")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t_start = time.time()
    n_pool, n_skip, n_ho = (6, 0, 2) if a.tiny else (40, 10, 50)
    ks = [int(k) for k in a.ks.split(",")]
    methods = a.methods.split(",")

    two = TwoHead(load_base_model(dev)).to(dev).eval()
    two.ul_head.load_state_dict(torch.load(CKPT_DIR / a.ckpt, map_location=dev,
                                           weights_only=True))
    for p in two.ul_head.parameters():
        p.requires_grad_(False)
    pristine = copy.deepcopy(two.m.state_dict())
    named = dict(two.m.named_parameters())
    arl = [n for n in named if n.startswith("arl.")]
    print(f"UL head {a.ckpt} | ARL {sum(named[n].numel() for n in arl):,} params | ks {ks} | methods {methods}",
          flush=True)

    results = []
    for spec in a.only.split(","):
        cm, ds, ms = spec.split("-")
        ds, ms = int(ds), int(ms)
        hist, dl, ul = load_scenario(cm, ds, ms, "gen", 0, n_pool + n_skip + n_ho)
        noisy = add_vanilla_noise(hist, a.snr, seed=4321)          # same noise as Gate B / Stage 3
        xs = [to_sep(noisy[i:i + 1]).to(dev) for i in range(len(noisy))]
        dls = [to_sep(dl[i:i + 1]).to(dev) for i in range(len(dl))]
        uls = [to_sep(ul[i:i + 1]).to(dev) for i in range(len(ul))]
        ho = slice(n_pool + n_skip, None)
        two.m.load_state_dict(pristine)
        frozen = mean_dl(two, xs[ho], dls[ho])
        row = {"cm": cm, "ds_ns": ds, "ms": ms, "frozen_dl": frozen, "runs": []}
        print(f"\ncm_{cm} ds {ds} ns ms {ms}: frozen held-out DL {frozen:.4f} ({db(frozen):+.2f} dB)", flush=True)
        order = list(range(n_pool))
        random.Random(a.draw_seed).shuffle(order)                    # which samples carry DL reports
        for k in ks:
            labelled = order[:k]
            for meth in methods:
                t0 = time.time()
                two.m.load_state_dict(pristine)
                for p in two.m.parameters():
                    p.requires_grad_(False)
                params = [named[n] for n in arl]
                for p in params:
                    p.requires_grad_(True)
                opt = torch.optim.Adam(params, lr=a.lr)
                rng = random.Random(7)
                traj = [(0, frozen)]
                for step in range(1, a.steps + 1):
                    grads = [torch.zeros_like(p) for p in params]
                    b = min(4, k)
                    for i in rng.sample(labelled, b):
                        _, g = chunked_loss_grads(two, xs[i], dls[i], "dl", params, a.chunk)
                        for acc, gi in zip(grads, g):
                            acc += gi / b
                    if meth == "hybrid":
                        for i in rng.sample(range(n_pool), 4):
                            _, g = chunked_loss_grads(two, xs[i], uls[i], "ul", params, a.chunk)
                            for acc, gi in zip(grads, g):
                                acc += a.lam * gi / 4
                    for p, g in zip(params, grads):
                        p.grad = g
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if step % a.eval_every == 0:
                        traj.append((step, mean_dl(two, xs[ho], dls[ho])))
                for p in params:
                    p.requires_grad_(False)
                final = traj[-1][1]
                best_step, best = min(traj, key=lambda t: t[1])
                run = {"k": k, "method": meth, "gain_db": db(frozen) - db(final),
                       "hindsight_gain_db": db(frozen) - db(best), "hindsight_step": best_step,
                       "labelled": labelled, "traj": traj}
                row["runs"].append(run)
                print(f"  k={k:2d} {meth:6s}: DL gain {run['gain_db']:+.2f} dB after {a.steps} steps "
                      f"(hindsight {run['hindsight_gain_db']:+.2f} @ {best_step}) | " +
                      " ".join(f"{s}:{v:.3f}" for s, v in traj) + f"  ({time.time() - t0:.0f} s)", flush=True)
        results.append(row)
        if dev.type == "cuda" and len(results) == 1:
            print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

    two.m.load_state_dict(pristine)
    print("\nSUMMARY - held-out DL gain (dB) after the fixed number of steps:")
    for r in results:
        cells = [f"k={x['k']} {x['method']} {x['gain_db']:+.2f}" for x in r["runs"]]
        print(f"  cm_{r['cm']} ds {r['ds_ns']} ms {r['ms']}: " + " | ".join(cells))
    summary = {"settings": vars(a), "results": results, "minutes": round((time.time() - t_start) / 60, 1)}
    if not a.dry_run:
        out = RESULTS_DIR / a.out
        out.write_text(json.dumps(summary, indent=2))
        print(f"saved {out}")
    print(f"total {summary['minutes']} min")


if __name__ == "__main__":
    main()
