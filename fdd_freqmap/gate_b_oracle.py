"""
GATE B - oracle headroom: how much better could the model get in a NEW scenario if we adapted
it with the TRUE downlink answers? (Deliberate cheating = an upper bound for any honest method.)

For each scenario: samples 0-49 = adaptation set, samples 50-99 = held-out evaluation set
(same scenario, never used for adaptation). Noise: AWGN at the given SNR, fixed seeds.
Each step: Adam on the DOWNLINK error of a few random adaptation samples, updating one
parameter subset only. Held-out downlink NMSE is measured every few steps.

Decision rule (pre-registered): best held-out gain of the small subset
   < 1 dB in all scenarios -> stop;  1-2 dB -> marginal;  > 2 dB -> proceed.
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

SCENARIOS = [("A", 400, 10), ("A", 30, 10), ("B", 100, 10), ("A", 100, 45)]


def subsets_of(two):
    named = dict(two.m.named_parameters())
    return named, {
        "arl_norms": [n for n in named if n.startswith("arl.") and "layernorm" in n],
        "arl_all": [n for n in named if n.startswith("arl.")],
        "full_model": [n for n in named if not n.startswith("denoiser.")],   # denoiser sits before the
    }                                                                        # batch normaliser (see common.py)


def evaluate(two, xs, ys):
    """Mean row-NMSE (DL head) over held-out samples, one sample (32 antennas) per forward."""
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
    ap.add_argument("--adapt", type=int, default=50)
    ap.add_argument("--heldout", type=int, default=50)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4, help="samples per step")
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--scenarios", type=int, default=len(SCENARIOS))
    ap.add_argument("--subsets", default="arl_norms,arl_all,full_model")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device)
    lr = {"arl_norms": 1e-3, "arl_all": 1e-4, "full_model": 3e-5}
    t_start = time.time()

    base = load_base_model(dev)
    two = TwoHead(base).to(dev).eval()
    pristine = copy.deepcopy(two.m.state_dict())
    named, subsets = subsets_of(two)
    chosen = a.subsets.split(",")
    print("subsets:", {k: f"{sum(named[n].numel() for n in subsets[k]):,} params, lr {lr[k]}" for k in chosen})

    results = []
    for cm, ds, ms in SCENARIOS[:a.scenarios]:
        hist, dl, _ = load_scenario(cm, ds, ms, "gen", 0, a.adapt + a.heldout)
        noisy = add_vanilla_noise(hist, a.snr, seed=4321)
        xs = [to_sep(noisy[i:i + 1]).to(dev) for i in range(len(noisy))]
        ys = [to_sep(dl[i:i + 1]).to(dev) for i in range(len(dl))]
        ad_x, ad_y = xs[:a.adapt], ys[:a.adapt]
        ho_x, ho_y = xs[a.adapt:], ys[a.adapt:]
        two.m.load_state_dict(pristine)
        frozen = evaluate(two, ho_x, ho_y)
        row = {"cm": cm, "ds_ns": ds, "ms": ms, "frozen_nmse": frozen}
        print(f"\ncm_{cm} ds {ds} ns ms {ms}: frozen held-out DL NMSE {frozen:.4f} ({db(frozen):+.2f} dB)", flush=True)
        for k in chosen:
            t0 = time.time()
            two.m.load_state_dict(pristine)
            for p in two.m.parameters():
                p.requires_grad_(False)
            params = [named[n] for n in subsets[k]]
            for p in params:
                p.requires_grad_(True)
            opt = torch.optim.Adam(params, lr=lr[k])
            rng = random.Random(7)
            traj = [(0, frozen)]
            for step in range(1, a.steps + 1):
                idx = rng.sample(range(a.adapt), a.batch)
                grads = [torch.zeros_like(p) for p in params]
                for i in idx:
                    _, g = chunked_loss_grads(two, ad_x[i], ad_y[i], "dl", params, a.chunk)
                    for acc, gi in zip(grads, g):
                        acc += gi / a.batch
                for p, g in zip(params, grads):
                    p.grad = g
                opt.step()
                opt.zero_grad(set_to_none=True)
                if step % a.eval_every == 0:
                    traj.append((step, evaluate(two, ho_x, ho_y)))
            for p in params:
                p.requires_grad_(False)
            best_step, best = min(traj, key=lambda t: t[1])
            row[f"{k}_best_nmse"] = best
            row[f"{k}_best_step"] = best_step
            row[f"{k}_gain_db"] = db(frozen) - db(best)
            row[f"{k}_traj"] = traj
            print(f"  {k:11s} best held-out NMSE {best:.4f} at step {best_step:3d}  -> gain "
                  f"{row[f'{k}_gain_db']:+.2f} dB   trajectory " +
                  " ".join(f"{s}:{v:.3f}" for s, v in traj) + f"  ({time.time() - t0:.0f} s)", flush=True)
        results.append(row)
        if dev.type == "cuda" and len(results) == 1:
            print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

    two.m.load_state_dict(pristine)
    print("\nSUMMARY - oracle gain (dB) on held-out samples:")
    for r in results:
        print(f"  cm_{r['cm']} ds {r['ds_ns']:3d} ms {r['ms']:2d}: " +
              "  ".join(f"{k} {r[f'{k}_gain_db']:+.2f}" for k in chosen))
    summary = {"settings": vars(a), "lr": lr, "results": results,
               "minutes": round((time.time() - t_start) / 60, 1)}
    if not a.dry_run:
        out = RESULTS_DIR / "week3_gate_b.json"
        out.write_text(json.dumps(summary, indent=2))
        print(f"saved {out}")
    print(f"total {summary['minutes']} min")


if __name__ == "__main__":
    main()
