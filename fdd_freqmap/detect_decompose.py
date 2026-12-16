"""
DETECT + DECOMPOSE - two cheap, forward-only checks (no training, no adaptation).

(1) DETECT: can the base station tell, WITHOUT any DL labels, that the model is in trouble?
    Label-free scores per sample:
      knn   : distance of the model's internal features to the 10 nearest TRAINING samples   (PRIMARY)
      maha  : Mahalanobis distance of the features (PCA-32) to the training features
      ul    : the UL head's own error on the free future UL
      phys  : how unusual the estimated delay spread / time correlation of the past UL is
    "Bad" sample = frozen DL NMSE > 0.54 (2 x the published average error 0.27). Labels are used only to SCORE
    the detectors. Alarm threshold = 95th percentile of each score on training samples (no test data used).
(2) DECOMPOSE: is the extra error in new conditions the frequency translation (UL->DL) or the time forecast?
    Same-band forecast error = UL head NMSE (UL->UL, no frequency jump); cross-band = DL head NMSE (UL->DL).

Data: feature bank = 27 training folders x 40 samples (every 25th); in-distribution test = 27 regular-test
folders x 30 samples; new conditions = the 11 generalization scenarios x 100 samples. All at SNR 10 dB.

Decision rules (pre-registered):
  D  Detection works if the PRIMARY score (knn) has AUROC >= 0.80 for bad vs not-bad (pooled test samples),
     and at its training-based threshold it catches >= 70% of bad samples with <= 20% false alarms on the
     in-distribution test samples.
  E  The error split holds if (E1) in-distribution, the median per-folder DL/UL error ratio is <= 2, and
     (E2) among new scenarios with mean DL NMSE > 0.54, the mean UL NMSE stays < 0.54 in >= 2/3 of them.
"""
import argparse
import json
import math
import statistics as st
import time

import torch

from fdd_freqmap.common import PROJECT_ROOT, CKPT_DIR, RESULTS_DIR, TwoHead, add_vanilla_noise, load_base_model, load_scenario, nmse_rows, to_sep

GEN = ["A-30-10", "A-50-10", "A-100-10", "A-200-10", "A-300-10", "A-400-10", "A-100-3", "A-100-30",
       "A-100-45", "B-100-10", "E-100-10"]
TRAIN = [(cm, ds, ms) for cm in "ACD" for ds in (30, 100, 300) for ms in (1, 10, 30)]
BAD = 0.54
DF_HZ = 30e3


def physics(hist_c):
    """Label-free physical descriptors of one noisy past-UL sample [32, 16, 300] complex."""
    h = hist_c.to(torch.complex64)
    H = torch.fft.fft(h, n=600, dim=-1)                       # zero-padded -> linear autocorrelation
    acf = torch.fft.ifft(H.abs() ** 2, dim=-1).sum(dim=(0, 1))
    r = acf.abs() / acf[0].abs()
    below = (r[1:300] < 0.5).nonzero()
    bc = int(below[0]) + 1 if len(below) else 300            # coherence bandwidth in subcarriers
    ds_est = 1.0 / (5 * bc * DF_HZ)
    p0 = (h.abs() ** 2).sum()
    rho1 = float((h[:, :-1, :] * h[:, 1:, :].conj()).sum().abs() / p0)
    return math.log(ds_est), rho1


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    allv = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    i, rank_sum = 0, 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        rank_sum += sum(r for t in range(i, j + 1) if allv[t][1] == 1)
        i = j + 1
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--bank-step", type=int, default=25)
    ap.add_argument("--reg-per-folder", type=int, default=30)
    ap.add_argument("--gen-per-scenario", type=int, default=100)
    ap.add_argument("--ckpt", default="ul_head_all27.pt")
    ap.add_argument("--out", default="week5_detect_decompose.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tiny", action="store_true", help="testing only")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t_start = time.time()
    two = TwoHead(load_base_model(dev)).to(dev).eval()
    two.ul_head.load_state_dict(torch.load(CKPT_DIR / a.ckpt, map_location=dev,
                                           weights_only=True))
    train_list = TRAIN[:2] if a.tiny else TRAIN
    gen_list = GEN[:2] if a.tiny else GEN

    def run(hist, dl, ul, group, seed):
        noisy = add_vanilla_noise(hist, a.snr, seed=seed)
        out = []
        with torch.no_grad():
            for i in range(len(noisy)):
                x = to_sep(noisy[i:i + 1]).to(dev)
                xn, mean, std = two.normalise(x)
                z = two.trunk(xn)
                p_dl, p_ul = two.heads(z, mean, std)
                feat = torch.cat([z.mean(dim=(0, 1)), z.std(dim=(0, 1))]).float().cpu()
                lds, rho1 = physics(noisy[i])
                out.append({"group": group, "feat": feat, "lds": lds, "rho1": rho1,
                            "ul": float(nmse_rows(p_ul, to_sep(ul[i:i + 1]).to(dev)).mean()),
                            "dl": float(nmse_rows(p_dl, to_sep(dl[i:i + 1]).to(dev)).mean())})
        return out

    bank, reg, gen = [], [], []
    for k, (cm, ds, ms) in enumerate(train_list):
        hist, dl, ul = load_scenario(cm, ds, ms, "train", 0, None, a.bank_step)
        if a.tiny:
            hist, dl, ul = hist[:3], dl[:3], ul[:3]
        bank += run(hist, dl, ul, f"train {cm}-{ds}-{ms}", 500 + k)
        hist, dl, ul = load_scenario(cm, ds, ms, "test", 0, 3 if a.tiny else a.reg_per_folder)
        reg += run(hist, dl, ul, f"{cm}-{ds}-{ms}", 600 + k)
        print(f"[{k + 1:2d}/{len(train_list)}] train+regular {cm}-{ds}-{ms} done ({time.time() - t_start:.0f} s)",
              flush=True)
    for k, spec in enumerate(gen_list):
        cm, ds, ms = spec.split("-")
        hist, dl, ul = load_scenario(cm, int(ds), int(ms), "gen", 0, 3 if a.tiny else a.gen_per_scenario)
        gen += run(hist, dl, ul, spec, 700 + k)
        print(f"gen {spec} done ({time.time() - t_start:.0f} s)", flush=True)

    # ---------------- scores (fitted on the training bank only)
    B = torch.stack([s["feat"] for s in bank])
    mu, sd = B.mean(0), B.std(0) + 1e-6
    Bz = (B - mu) / sd
    U, S, Vt = torch.linalg.svd(Bz, full_matrices=False)
    ncomp = min(32, Vt.shape[0])
    P = Vt[:ncomp].T / (S[:ncomp] / math.sqrt(max(len(bank) - 1, 1)))
    phys_B = torch.tensor([[s["lds"], s["rho1"]] for s in bank])
    pm, pcov = phys_B.mean(0), torch.cov(phys_B.T) + 1e-6 * torch.eye(2)
    pinv = torch.linalg.inv(pcov)

    def score_all(samples, is_bank=False):
        F = (torch.stack([s["feat"] for s in samples]) - mu) / sd
        D = torch.cdist(F, Bz)
        kk = min(10, Bz.shape[0] - 1)
        knn = (D.sort(dim=1).values[:, 1:kk + 1] if is_bank else D.sort(dim=1).values[:, :kk]).mean(1)
        maha = ((F @ P) ** 2).sum(1)
        ph = torch.tensor([[s["lds"], s["rho1"]] for s in samples]) - pm
        phys = ((ph @ pinv) * ph).sum(1)
        for s, a1, a2, a3 in zip(samples, knn.tolist(), maha.tolist(), phys.tolist()):
            s["knn"], s["maha"], s["phys"] = a1, a2, a3
            s["ulscore"] = s["ul"]

    score_all(bank, True)
    score_all(reg)
    score_all(gen)
    names = {"knn": "knn", "maha": "maha", "ul": "ulscore", "phys": "phys"}
    thr = {n: sorted(s[f] for s in bank)[int(0.95 * (len(bank) - 1))] for n, f in names.items()}

    test = reg + gen
    labels = [s["dl"] > BAD for s in test]
    det = {}
    print("\n=== (1) DETECTION: flag samples whose DL error is > 0.54, without labels ===")
    print(f"bad samples: {sum(labels)} of {len(test)} test samples "
          f"(in-distribution bad: {sum(s['dl'] > BAD for s in reg)} of {len(reg)})")
    print(f"{'score':<6}{'AUROC':>7}{'caught':>9}{'false alarms (in-dist)':>24}")
    for n, f in names.items():
        sc = [s[f] for s in test]
        au = auroc(sc, labels)
        caught = sum(1 for s, l in zip(test, labels) if l and s[f] > thr[n]) / max(sum(labels), 1)
        fa = sum(1 for s in reg if s["dl"] <= BAD and s[f] > thr[n]) / max(sum(s["dl"] <= BAD for s in reg), 1)
        det[n] = {"auroc": au, "caught": caught, "false_alarm_in_dist": fa, "threshold": thr[n]}
        print(f"{n:<6}{au:>7.2f}{100 * caught:>8.0f}%{100 * fa:>23.0f}%")
    print("\nper new scenario: mean DL error | % flagged by knn | by maha | by ul | by phys")
    per_gen = []
    for spec in gen_list:
        ss = [s for s in gen if s["group"] == spec]
        row = {"scenario": spec, "dl": st.mean(s["dl"] for s in ss), "ul": st.mean(s["ul"] for s in ss)}
        for n, f in names.items():
            row[f"flag_{n}"] = sum(s[f] > thr[n] for s in ss) / len(ss)
        per_gen.append(row)
        print(f"  {spec:<10} DL {row['dl']:.3f} | " + " | ".join(f"{100 * row[f'flag_{n}']:3.0f}%" for n in names))
    rflag = {n: sum(s[names[n]] > thr[n] for s in reg) / len(reg) for n in names}
    print("  in-distribution (regular test): " + " | ".join(f"{n} {100 * v:.0f}%" for n, v in rflag.items()))
    d = det["knn"]
    D_ok = d["auroc"] >= 0.80 and d["caught"] >= 0.70 and d["false_alarm_in_dist"] <= 0.20
    print(f"\nRULE D (primary = knn): AUROC {d['auroc']:.2f} (need >= 0.80), caught {100 * d['caught']:.0f}% "
          f"(need >= 70%), false alarms {100 * d['false_alarm_in_dist']:.0f}% (need <= 20%) -> "
          f"{'PASS' if D_ok else 'FAIL'}")

    print("\n=== (2) ERROR SPLIT: same-band (UL->UL) vs cross-band (UL->DL) error ===")
    per_reg = []
    for cm, ds, ms in train_list:
        ss = [s for s in reg if s["group"] == f"{cm}-{ds}-{ms}"]
        per_reg.append({"folder": f"{cm}-{ds}-{ms}", "ul": st.mean(s["ul"] for s in ss),
                        "dl": st.mean(s["dl"] for s in ss)})
    ratios = [r["dl"] / r["ul"] for r in per_reg]
    print(f"in-distribution (27 folders): median DL {st.median(r['dl'] for r in per_reg):.3f}, "
          f"median UL {st.median(r['ul'] for r in per_reg):.3f}, median DL/UL ratio {st.median(ratios):.2f}")
    print("new scenarios:  scenario | UL->UL error | UL->DL error | ratio")
    for r in per_gen:
        print(f"  {r['scenario']:<10} {r['ul']:8.3f} {r['dl']:12.3f} {r['dl'] / r['ul']:8.1f}")
    badgen = [r for r in per_gen if r["dl"] > BAD]
    e2 = sum(r["ul"] < BAD for r in badgen)
    E1 = st.median(ratios) <= 2
    E2 = bool(badgen) and e2 >= math.ceil(2 * len(badgen) / 3)
    print(f"\nRULE E: E1 in-distribution ratio {st.median(ratios):.2f} (need <= 2) -> {'ok' if E1 else 'no'}; "
          f"E2 {e2} of {len(badgen)} bad new scenarios keep UL error < 0.54 (need >= 2/3) -> {'ok' if E2 else 'no'}"
          f" => {'PASS' if (E1 and E2) else 'FAIL'}")

    strip = lambda L: [{k: v for k, v in s.items() if k != "feat"} for s in L]
    summary = {"settings": vars(a), "thresholds": thr, "detection": det, "rule_D_pass": D_ok,
               "per_gen": per_gen, "per_regular": per_reg, "rule_E_pass": E1 and E2,
               "regular_flag_rate": rflag, "samples": {"bank": strip(bank), "regular": strip(reg), "gen": strip(gen)},
               "minutes": round((time.time() - t_start) / 60, 1)}
    (RESULTS_DIR / a.out).write_text(json.dumps(summary))
    print(f"\nsaved results/{a.out} | total {summary['minutes']} min")


if __name__ == "__main__":
    main()
