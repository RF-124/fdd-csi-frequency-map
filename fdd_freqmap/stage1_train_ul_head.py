"""
STAGE 1 - train the small UPLINK head on top of the frozen, published CSI-4CAST model.

Only the new UL head learns (461k parameters, 1.2% of the model). Nothing else changes.

Method (fast, and memory-safe on a 4 GB GPU):
  1. Run the frozen model once over each training sample (one sample = 32 antennas at a time,
     exactly like the published test) with the authors' training noise (random SNR 0-25 dB),
     and keep its internal transformer features (fp16) plus the per-sample scaling.
  2. Train the UL head on those saved features for many quick passes.
  3. Report uplink NMSE on held-out samples, compared with two reference points:
       - copy of the DL head (the starting point), and
       - "no prediction": repeat the last observed uplink snapshot 4 times.
"""
import argparse
import json
import math
import time

import torch

from fdd_freqmap.common import (PROJECT_ROOT, CKPT_DIR, RESULTS_DIR, TwoHead, add_vanilla_noise, load_base_model, load_scenario,
                        nmse_rows, to_sep)

TRAIN_FOLDERS = [("A", 30, 10), ("C", 100, 10), ("D", 300, 10)]
OUT_CKPT = CKPT_DIR / "ul_head_stage1.pt"
OUT_JSON = RESULTS_DIR / "week3_stage1_summary.json"


def extract(two, hist, ul, dl, device, seed):
    """Frozen-trunk features for each sample, with per-sample random training noise."""
    g = torch.Generator().manual_seed(seed)
    feats, means, stds, uls, dls, lasts = [], [], [], [], [], []
    for i in range(len(hist)):
        snr = float(torch.empty(1).uniform_(0, 25, generator=g))
        noisy = add_vanilla_noise(hist[i:i + 1], snr, seed=seed * 100000 + i)
        x = to_sep(noisy).to(device)
        with torch.no_grad():
            xn, mean, std = two.normalise(x)
            z = two.trunk(xn)
        feats.append(z.half().cpu()); means.append(mean.reshape(1).cpu()); stds.append(std.reshape(1).cpu())
        uls.append(to_sep(ul[i:i + 1])); dls.append(to_sep(dl[i:i + 1]))
        lasts.append(x[:, -1:, :].cpu())            # last observed (noisy) uplink snapshot
    return dict(z=torch.stack(feats), mean=torch.cat(means), std=torch.cat(stds),
                ul=torch.stack(uls), dl=torch.stack(dls), last=torch.stack(lasts))


def eval_heads(two, d, device, bs=16):
    """Mean row-NMSE of UL head, DL head (vs DL), copied-DL-head start, and no-prediction."""
    out = {"ul_head": 0.0, "dl_head_on_dl": 0.0, "no_prediction_ul": 0.0}
    n = len(d["z"])
    with torch.no_grad():
        for s in range(0, n, bs):
            z = d["z"][s:s + bs].to(device).float()               # [b, 32, 16, 768]
            b = z.shape[0]
            mean = d["mean"][s:s + bs].to(device).view(b, 1, 1, 1)
            std = d["std"][s:s + bs].to(device).view(b, 1, 1, 1)
            zf = z.reshape(b * 32, 16, -1)
            ul = (two.ul_head(zf).view(b, 32, 4, -1) * std + mean).reshape(b * 32, 4, -1)
            dl = (two.m.mlp(zf).view(b, 32, 4, -1) * std + mean).reshape(b * 32, 4, -1)
            ul_t = d["ul"][s:s + bs].to(device).reshape(b * 32, 4, -1)
            dl_t = d["dl"][s:s + bs].to(device).reshape(b * 32, 4, -1)
            last = d["last"][s:s + bs].to(device).reshape(b * 32, 1, -1).repeat(1, 4, 1)
            out["ul_head"] += float(nmse_rows(ul, ul_t).mean()) * b
            out["dl_head_on_dl"] += float(nmse_rows(dl, dl_t).mean()) * b
            out["no_prediction_ul"] += float(nmse_rows(last, ul_t).mean()) * b
    return {k: v / n for k, v in out.items()}


def db(x):
    return 10 * math.log10(max(x, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-folder", type=int, default=1000)
    ap.add_argument("--val-per-folder", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16, help="samples per step (x32 antennas)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--folders", type=int, default=len(TRAIN_FOLDERS), help="testing only: use fewer")
    ap.add_argument("--dry-run", action="store_true", help="do not save checkpoint/summary")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t_start = time.time()
    print(f"device {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    torch.manual_seed(0)
    base = load_base_model(dev)
    two = TwoHead(base).to(dev).eval()

    # ---- 1. features
    train_parts, val_parts = [], []
    for k, (cm, ds, ms) in enumerate(TRAIN_FOLDERS[:a.folders]):
        t0 = time.time()
        hist, dl, ul = load_scenario(cm, ds, ms, "train", 0, a.max_per_folder)
        n = len(hist)
        nv = min(a.val_per_folder, max(1, n // 10))
        train_parts.append(extract(two, hist[:-nv], ul[:-nv], dl[:-nv], dev, seed=10 + k))
        val_parts.append(extract(two, hist[-nv:], ul[-nv:], dl[-nv:], dev, seed=90 + k))
        del hist, dl, ul
        print(f"features cm_{cm}_ds_{ds:03d}_ms_{ms:03d}: {n - nv} train + {nv} val samples "
              f"({time.time() - t0:.0f} s)", flush=True)
    cat = lambda parts: {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    tr, va = cat(train_parts), cat(val_parts)
    del train_parts, val_parts
    if dev.type == "cuda":
        print(f"peak GPU memory during feature pass: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    before = eval_heads(two, va, dev)
    print(f"\nBEFORE training (validation): UL head (copy of DL head) NMSE {before['ul_head']:.4f} "
          f"({db(before['ul_head']):+.2f} dB) | no-prediction UL {before['no_prediction_ul']:.4f} "
          f"({db(before['no_prediction_ul']):+.2f} dB) | DL head on DL {before['dl_head_on_dl']:.4f} "
          f"({db(before['dl_head_on_dl']):+.2f} dB)", flush=True)

    # ---- 2. train the UL head only
    opt = torch.optim.Adam(two.ul_head.parameters(), lr=a.lr)
    n = len(tr["z"])
    steps = a.epochs * math.ceil(n / a.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=a.lr * 0.01)
    history, best, best_state = [], float("inf"), None
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        run = 0.0
        for s in range(0, n, a.batch):
            idx = perm[s:s + a.batch]
            b = len(idx)
            z = tr["z"][idx].to(dev).float().reshape(b * 32, 16, -1)
            mean = tr["mean"][idx].to(dev).view(b, 1, 1, 1)
            std = tr["std"][idx].to(dev).view(b, 1, 1, 1)
            ul_t = tr["ul"][idx].to(dev).reshape(b * 32, 4, -1)
            ul = (two.ul_head(z).view(b, 32, 4, -1) * std + mean).reshape(b * 32, 4, -1)
            loss = nmse_rows(ul, ul_t).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            run += float(loss) * b
        v = eval_heads(two, va, dev)["ul_head"]
        history.append({"epoch": ep + 1, "train_ul_nmse": run / n, "val_ul_nmse": v})
        if v < best:
            best, best_state = v, {k: t.detach().cpu().clone() for k, t in two.ul_head.state_dict().items()}
        print(f"epoch {ep + 1:3d}/{a.epochs}  train UL NMSE {run / n:.4f}  val UL NMSE {v:.4f} ({db(v):+.2f} dB)",
              flush=True)

    two.ul_head.load_state_dict(best_state)
    after = eval_heads(two, va, dev)
    print(f"\nAFTER training (validation, best epoch): UL head NMSE {after['ul_head']:.4f} "
          f"({db(after['ul_head']):+.2f} dB) vs no-prediction {after['no_prediction_ul']:.4f} "
          f"({db(after['no_prediction_ul']):+.2f} dB)")

    summary = {"settings": vars(a), "train_samples": n, "val_samples": len(va["z"]),
               "before": before, "after": after, "history": history,
               "minutes": round((time.time() - t_start) / 60, 1)}
    if not a.dry_run:
        torch.save(best_state, OUT_CKPT)
        OUT_JSON.write_text(json.dumps(summary, indent=2))
        print(f"saved {OUT_CKPT} and {OUT_JSON}")
    print(f"total {summary['minutes']} min")


if __name__ == "__main__":
    main()
