"""
STAGE 1b - retrain the UPLINK head on ALL 27 training conditions (removes the Gate A confound).

Same method as Stage 1 (fdd_freqmap/stage1_train_ul_head.py): the published model stays frozen, only the
small UL head (461k parameters) learns. The difference is the data:
  Stage 1  : 3 training folders x 1000 samples  (A-30-10, C-100-10, D-300-10)
  Stage 1b : all 27 training folders x 200 samples (every 5th sample, so the whole folder is covered)
So the total amount of data is similar, but it now covers every condition the model was trained on.

Memory: features are kept in RAM as fp16 (~5 GB for 5,400 samples). GPU use stays below 1 GB.

Outputs (nothing existing is overwritten):
  checkpoints/ul_head_all27.pt
  results/week3_stage1b_all27_summary.json   (overall + per-condition validation results,
                                               compared with the old 3-folder head)
"""
import argparse
import json
import math
import time

import torch

from fdd_freqmap.common import (PROJECT_ROOT, CKPT_DIR, RESULTS_DIR, TwoHead, add_vanilla_noise, load_base_model, load_scenario,
                        nmse_rows, to_sep)

ALL27 = [(cm, ds, ms) for cm in "ACD" for ds in (30, 100, 300) for ms in (1, 10, 30)]
OLD_CKPT = CKPT_DIR / "ul_head_stage1.pt"
OUT_CKPT = CKPT_DIR / "ul_head_all27.pt"
OUT_JSON = RESULTS_DIR / "week3_stage1b_all27_summary.json"


def extract(two, hist, ul, dl, device, seed, cond_id, keep_eval):
    """Frozen-trunk features per sample (random training SNR 0-25 dB), stored as fp16."""
    g = torch.Generator().manual_seed(seed)
    out = {k: [] for k in ("z", "mean", "std", "ul", "cond")}
    if keep_eval:
        out.update(dl=[], last=[])
    for i in range(len(hist)):
        snr = float(torch.empty(1).uniform_(0, 25, generator=g))
        noisy = add_vanilla_noise(hist[i:i + 1], snr, seed=seed * 100000 + i)
        x = to_sep(noisy).to(device)
        with torch.no_grad():
            xn, mean, std = two.normalise(x)
            z = two.trunk(xn)
        out["z"].append(z.half().cpu())
        out["mean"].append(mean.reshape(1).cpu()); out["std"].append(std.reshape(1).cpu())
        out["ul"].append(to_sep(ul[i:i + 1]).half())
        out["cond"].append(torch.tensor([cond_id]))
        if keep_eval:
            out["dl"].append(to_sep(dl[i:i + 1]).half())
            out["last"].append(x[:, -1:, :].half().cpu())
    return {k: (torch.stack(v) if k in ("z", "ul", "dl", "last") else torch.cat(v)) for k, v in out.items()}


def per_sample_nmse(two, head, d, device, bs=16):
    """Per-sample mean row-NMSE for: given head vs UL, DL head vs DL, no-prediction vs UL."""
    res = {"head": [], "dl": [], "nopred": []}
    with torch.no_grad():
        for s in range(0, len(d["z"]), bs):
            z = d["z"][s:s + bs].to(device).float()
            b = z.shape[0]
            mean = d["mean"][s:s + bs].to(device).view(b, 1, 1, 1)
            std = d["std"][s:s + bs].to(device).view(b, 1, 1, 1)
            zf = z.reshape(b * 32, 16, -1)
            ul_t = d["ul"][s:s + bs].to(device).float().reshape(b * 32, 4, -1)
            dl_t = d["dl"][s:s + bs].to(device).float().reshape(b * 32, 4, -1)
            last = d["last"][s:s + bs].to(device).float().reshape(b * 32, 1, -1).repeat(1, 4, 1)
            ul = (head(zf).view(b, 32, 4, -1) * std + mean).reshape(b * 32, 4, -1)
            dl = (two.m.mlp(zf).view(b, 32, 4, -1) * std + mean).reshape(b * 32, 4, -1)
            for key, p, t in (("head", ul, ul_t), ("dl", dl, dl_t), ("nopred", last, ul_t)):
                res[key] += nmse_rows(p, t).view(b, -1).mean(1).tolist()
    return {k: torch.tensor(v) for k, v in res.items()}


def db(x):
    return 10 * math.log10(max(float(x), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=5, help="take every Nth sample of each folder")
    ap.add_argument("--val-per-folder", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--folders", type=int, default=len(ALL27), help="testing only: use fewer")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="do not save checkpoint/summary")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t_start = time.time()
    print(f"device {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""), flush=True)

    torch.manual_seed(0)
    two = TwoHead(load_base_model(dev)).to(dev).eval()
    conds = ALL27[:a.folders]

    # ---- 1. features from every training condition
    # Buffers are allocated once and filled folder by folder, so RAM never holds two copies.
    tr, va, pos = {}, {}, {"tr": 0, "va": 0}

    def put(buf, key, part, n_total):
        for name, t in part.items():
            if name not in buf:
                buf[name] = torch.empty((n_total,) + tuple(t.shape[1:]), dtype=t.dtype)
            buf[name][pos[key]:pos[key] + len(t)] = t
        pos[key] += len(next(iter(part.values())))

    for k, (cm, ds, ms) in enumerate(conds):
        t0 = time.time()
        hist, dl, ul = load_scenario(cm, ds, ms, "train", 0, None, a.step)
        nv = a.val_per_folder
        ntr = len(hist) - nv
        put(tr, "tr", extract(two, hist[:-nv], ul[:-nv], dl[:-nv], dev, 200 + k, k, False), ntr * len(conds))
        put(va, "va", extract(two, hist[-nv:], ul[-nv:], dl[-nv:], dev, 300 + k, k, True), nv * len(conds))
        print(f"[{k + 1:2d}/{len(conds)}] features cm_{cm}_ds_{ds:03d}_ms_{ms:03d}: "
              f"{ntr} train + {nv} val ({time.time() - t0:.0f} s)", flush=True)
        del hist, dl, ul
    tr = {name: t[:pos["tr"]] for name, t in tr.items()}
    va = {name: t[:pos["va"]] for name, t in va.items()}
    print(f"{len(tr['z'])} train / {len(va['z'])} val samples; features use "
          f"{sum(t.numel() * t.element_size() for t in list(tr.values()) + list(va.values())) / 1e9:.1f} GB RAM",
          flush=True)

    # reference points on the SAME validation samples
    start = per_sample_nmse(two, two.ul_head, va, dev)            # copied DL head (untrained for UL)
    old = None
    if OLD_CKPT.exists():
        import copy
        old_head = copy.deepcopy(two.ul_head)
        old_head.load_state_dict(torch.load(OLD_CKPT, map_location=dev, weights_only=True))
        old = per_sample_nmse(two, old_head, va, dev)
        del old_head
        print(f"old 3-folder UL head on the new validation set: {old['head'].mean():.4f} "
              f"({db(old['head'].mean()):+.2f} dB)", flush=True)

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
            ul_t = tr["ul"][idx].to(dev).float().reshape(b * 32, 4, -1)
            ul = (two.ul_head(z).view(b, 32, 4, -1) * std + mean).reshape(b * 32, 4, -1)
            loss = nmse_rows(ul, ul_t).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            run += float(loss) * b
        v = float(per_sample_nmse(two, two.ul_head, va, dev)["head"].mean())
        history.append({"epoch": ep + 1, "train_ul_nmse": run / n, "val_ul_nmse": v})
        if v < best:
            best, best_state = v, {k2: t.detach().cpu().clone() for k2, t in two.ul_head.state_dict().items()}
        print(f"epoch {ep + 1:3d}/{a.epochs}  train UL NMSE {run / n:.4f}  val UL NMSE {v:.4f} ({db(v):+.2f} dB)",
              flush=True)

    two.ul_head.load_state_dict(best_state)
    new = per_sample_nmse(two, two.ul_head, va, dev)

    # ---- 3. per-condition table
    rows = []
    print(f"\n{'condition':<22}{'new UL':>9}{'old UL':>9}{'no-pred':>9}{'DL head':>9}")
    for k, (cm, ds, ms) in enumerate(conds):
        m = va["cond"] == k
        r = {"cm": cm, "ds_ns": ds, "ms": ms, "new_ul": float(new["head"][m].mean()),
             "old_ul": float(old["head"][m].mean()) if old else None,
             "no_pred_ul": float(new["nopred"][m].mean()), "dl_head_dl": float(new["dl"][m].mean())}
        rows.append(r)
        print(f"cm_{cm}_ds_{ds:03d}_ms_{ms:03d}     {r['new_ul']:9.4f}"
              f"{(r['old_ul'] if old else float('nan')):9.4f}{r['no_pred_ul']:9.4f}{r['dl_head_dl']:9.4f}")
    overall = {"new_ul": float(new["head"].mean()), "old_ul": float(old["head"].mean()) if old else None,
               "copied_dl_head_ul": float(start["head"].mean()), "no_pred_ul": float(new["nopred"].mean()),
               "dl_head_dl": float(new["dl"].mean()),
               "worst_condition_new_ul": max(r["new_ul"] for r in rows),
               "worst_condition_old_ul": max(r["old_ul"] for r in rows) if old else None}
    print(f"\nOVERALL validation: new UL head {overall['new_ul']:.4f} ({db(overall['new_ul']):+.2f} dB) | "
          f"old 3-folder head {overall['old_ul'] if old else float('nan'):.4f} | no-prediction "
          f"{overall['no_pred_ul']:.4f} | worst condition new {overall['worst_condition_new_ul']:.4f}"
          + (f" vs old {overall['worst_condition_old_ul']:.4f}" if old else ""))

    summary = {"settings": vars(a), "train_samples": n, "val_samples": len(va["z"]), "overall": overall,
               "per_condition": rows, "history": history, "minutes": round((time.time() - t_start) / 60, 1)}
    if not a.dry_run:
        torch.save(best_state, OUT_CKPT)
        OUT_JSON.write_text(json.dumps(summary, indent=2))
        print(f"saved {OUT_CKPT} and {OUT_JSON}")
    print(f"total {summary['minutes']} min")


if __name__ == "__main__":
    main()
