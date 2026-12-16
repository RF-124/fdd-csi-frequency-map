"""
GATE A - does improving the UPLINK prediction push the DOWNLINK prediction in the right direction?

For each unseen (generalization) scenario we take samples with realistic noise and compute two
gradients with respect to a candidate set of parameters:
    g_UL = direction that reduces the UPLINK error   (available at deployment, for free)
    g_DL = direction that reduces the DOWNLINK error (uses true DL labels - measurement only)
If they point the same way (cosine > 0), adapting on the uplink will also help the downlink.

Reported per scenario and per parameter subset:
    cos_batch : cosine between the gradients summed over all samples of the scenario
                (this is the direction an adaptation step would actually take)
    cos_mean  : average of per-sample cosines (how consistent it is sample by sample)
Decision rule (pre-registered in the plan): median cos_batch > 0.2 and weaker for larger
delay spreads = strong; 0.05-0.2 = weak but usable; ~0 or negative = stop.
"""
import argparse
import json
import math
import time

import torch

from fdd_freqmap.common import (PROJECT_ROOT, CKPT_DIR, RESULTS_DIR, TwoHead, add_vanilla_noise, chunked_loss_grads, load_base_model,
                        load_scenario, to_sep)

# (cm, delay spread ns, speed m/s) - all are UNSEEN generalization scenarios we downloaded
SCENARIOS = [("A", 30, 10), ("A", 50, 10), ("A", 100, 10), ("A", 200, 10), ("A", 300, 10), ("A", 400, 10),
             ("A", 100, 3), ("A", 100, 30), ("A", 100, 45), ("B", 100, 10), ("E", 100, 10)]
BAND_GAP_MHZ = 13.5


def param_subsets(two):
    named = dict(two.m.named_parameters())
    def pick(pred):
        return [n for n in named if pred(n)]
    is_norm = lambda n: ("norm" in n or "_bn" in n or ".bn" in n) and (n.endswith("weight") or n.endswith("bias"))
    subsets = {
        "arl_norms": pick(lambda n: n.startswith("arl.") and "layernorm" in n),
        "arl_temporal": pick(lambda n: n.startswith("arl.temporal_proj")),
        "arl_subcarrier": pick(lambda n: n.startswith("arl.subcarrier_proj")),
        "arl_all": pick(lambda n: n.startswith("arl.")),
        "all_norms": pick(is_norm),
    }
    return named, subsets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=40, help="samples per scenario")
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--chunk", type=int, default=4, help="antennas per chunk (memory)")
    ap.add_argument("--scenarios", type=int, default=len(SCENARIOS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow-untrained", action="store_true", help="testing only")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ckpt", default="ul_head_stage1.pt", help="UL head file in checkpoints/")
    ap.add_argument("--out", default="week3_gate_a.json", help="result file name in results/")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t_start = time.time()

    torch.manual_seed(0)
    base = load_base_model(dev)
    two = TwoHead(base).to(dev).eval()
    ckpt = CKPT_DIR / a.ckpt
    if ckpt.exists():
        two.ul_head.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
        print(f"loaded trained UL head: {ckpt}")
    elif not a.allow_untrained:
        raise SystemExit("No trained UL head found - run Stage 1 first.")
    for p in two.ul_head.parameters():
        p.requires_grad_(False)

    named, subsets = param_subsets(two)
    union = sorted(set(n for v in subsets.values() for n in v))
    params = [named[n] for n in union]
    for p in params:
        p.requires_grad_(True)
    index = {n: i for i, n in enumerate(union)}
    print("parameter subsets:", {k: f"{sum(named[n].numel() for n in v):,}" for k, v in subsets.items()})

    def flat(grads, names):
        return torch.cat([grads[index[n]].reshape(-1) for n in names])

    rows = []
    for cm, ds, ms in SCENARIOS[:a.scenarios]:
        t0 = time.time()
        hist, dl, ul = load_scenario(cm, ds, ms, "gen", 0, a.samples)
        noisy = add_vanilla_noise(hist, a.snr, seed=1234)
        sum_ul = [torch.zeros_like(p) for p in params]
        sum_dl = [torch.zeros_like(p) for p in params]
        per_sample = {k: [] for k in subsets}
        loss_ul, loss_dl = 0.0, 0.0
        for i in range(len(noisy)):
            x = to_sep(noisy[i:i + 1]).to(dev)
            lu, gu = chunked_loss_grads(two, x, to_sep(ul[i:i + 1]).to(dev), "ul", params, a.chunk)
            ld, gd = chunked_loss_grads(two, x, to_sep(dl[i:i + 1]).to(dev), "dl", params, a.chunk)
            loss_ul += lu; loss_dl += ld
            for acc, g in zip(sum_ul, gu): acc += g
            for acc, g in zip(sum_dl, gd): acc += g
            for k, names in subsets.items():
                per_sample[k].append(float(torch.nn.functional.cosine_similarity(flat(gu, names), flat(gd, names), dim=0)))
        bc_mhz = 1e3 / (5 * ds)          # coherence bandwidth approx 1/(5*delay spread)
        row = {"cm": cm, "ds_ns": ds, "ms": ms, "band_gap_over_Bc": round(BAND_GAP_MHZ / bc_mhz, 2),
               "ul_nmse": loss_ul / len(noisy), "dl_nmse": loss_dl / len(noisy), "samples": len(noisy)}
        for k, names in subsets.items():
            row[f"cos_batch_{k}"] = float(torch.nn.functional.cosine_similarity(flat(sum_ul, names), flat(sum_dl, names), dim=0))
            row[f"cos_mean_{k}"] = sum(per_sample[k]) / len(per_sample[k])
            row[f"frac_pos_{k}"] = sum(c > 0 for c in per_sample[k]) / len(per_sample[k])
        rows.append(row)
        print(f"cm_{cm} ds {ds:3d} ns ms {ms:2d} (gap/Bc {row['band_gap_over_Bc']:5.1f}) | "
              f"UL NMSE {row['ul_nmse']:.3f} DL NMSE {row['dl_nmse']:.3f} | cos_batch: " +
              "  ".join(f"{k} {row[f'cos_batch_{k}']:+.3f}" for k in subsets) + f"  ({time.time() - t0:.0f} s)", flush=True)
        if dev.type == "cuda" and len(rows) == 1:
            print(f"   peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

    print("\nMEDIAN cos_batch over scenarios:")
    med = {}
    for k in subsets:
        vals = sorted(r[f"cos_batch_{k}"] for r in rows)
        med[k] = vals[len(vals) // 2]
        print(f"  {k:15s} {med[k]:+.3f}   (min {vals[0]:+.3f}, max {vals[-1]:+.3f})")
    summary = {"settings": vars(a), "median_cos_batch": med, "rows": rows,
               "subset_sizes": {k: sum(named[n].numel() for n in v) for k, v in subsets.items()},
               "minutes": round((time.time() - t_start) / 60, 1)}
    if not a.dry_run:
        out = RESULTS_DIR / a.out
        out.write_text(json.dumps(summary, indent=2))
        print(f"saved {out}")
    print(f"total {summary['minutes']} min")


if __name__ == "__main__":
    main()
