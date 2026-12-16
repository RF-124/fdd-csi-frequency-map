"""
FEW-SHOT STUDY - the big test: how few DL reports are enough, reliably, across scenarios?

Per scenario: samples 0-39 = pool (k of them carry a DL report), samples 50-99 = held-out (scoring).
For each of D random draws (which pool samples carry reports) and each k:
    ARL adaptation with the k reports (fixed recipe: 30 steps, lr 1e-4, batch min(4,k)).
At k in --full-at: also the whole model (all but the denoiser, lr 3e-5) for the "is the ARL enough?" test.
Score = held-out DL gain (dB) after the fixed 30 steps.

Crash-safe: results are saved after every scenario; re-running skips scenarios already done.

The 4 success tests (proposed 26 Nov; switch added 27 Nov, both before the run) are evaluated into VERDICT.txt.
MAIN METHOD = switched: adapt only if the frozen DL error on the k reports > 0.54 (2 x the published average 0.27),
otherwise keep the model unchanged (gain 0). "Always adapt" is reported alongside for comparison.
  T1 A few reports are enough: in scenarios with real room (new scenario, mean 40-report gain >= 1 dB),
     the mean 5-report gain is >= half the 40-report gain in at least 4 of them.
  T2 Reliable: in those scenarios, no single draw gives a negative 5-report gain (never worse than no adaptation).
  T3 Safe: in the known control scenario, the mean 5-report gain is >= -0.3 dB.
  T4 Partial is enough: median over room scenarios of (ARL gain / whole-model gain) at 5 reports >= 0.7.
Also logged per run: the frozen model's DL error ON THE k REPORTS (known in practice, since the reports are
the true DL), so a "switch" (adapt only if that error is high) can be evaluated from the same runs.
"""
import argparse
import copy
import json
import math
import random
import statistics as st
import time

import torch

from fdd_freqmap.common import (PROJECT_ROOT, CKPT_DIR, RESULTS_DIR, TwoHead, add_vanilla_noise, chunked_loss_grads, load_base_model,
                        load_scenario, nmse_rows, to_sep)

NEW = "A-50-10,A-200-10,A-400-10,A-100-3,A-100-45,B-100-10,E-100-10"
CONTROL = "A-30-10"


def mean_dl(two, xs, ys):
    tot = 0.0
    with torch.no_grad():
        for x, y in zip(xs, ys):
            dl, _ = two(x)
            tot += float(nmse_rows(dl, y).mean())
    return tot / len(xs)


def db(x):
    return 10 * math.log10(max(x, 1e-12))


def adapt(two, pristine, params, lr, xs, dls, labelled, k, steps, chunk, seed=7):
    two.m.load_state_dict(pristine)
    for p in two.m.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    rng = random.Random(seed)
    for _ in range(steps):
        grads = [torch.zeros_like(p) for p in params]
        b = min(4, k)
        for i in rng.sample(labelled, b):
            _, g = chunked_loss_grads(two, xs[i], dls[i], "dl", params, chunk)
            for acc, gi in zip(grads, g):
                acc += gi / b
        for p, g in zip(params, grads):
            p.grad = g
        opt.step()
        opt.zero_grad(set_to_none=True)
    for p in params:
        p.requires_grad_(False)


SWITCH = 0.54   # adapt only if the frozen DL error ON THE REPORTS exceeds 2 x the published average (0.27)


def _section(results, control, use_switch):
    lines, rows, room = [], [], []
    for r in results:
        name = f"{r['cm']}-{r['ds_ns']}-{r['ms']}"

        def g(k, kind="arl"):
            out = []
            for x in r["runs"]:
                if x["k"] == k and x["kind"] == kind:
                    on = (not use_switch) or x.get("frozen_err_on_reports", 1e9) > SWITCH
                    out.append(x["gain_db"] if on else 0.0)
            return out

        on5 = [x.get("frozen_err_on_reports", 1e9) > SWITCH for x in r["runs"] if x["k"] == 5 and x["kind"] == "arl"]
        k5, k40, f5 = g(5), g(40), g(5, "full")
        m5 = st.mean(k5) if k5 else float("nan")
        m40 = st.mean(k40) if k40 else float("nan")
        mf5 = st.mean(f5) if f5 else float("nan")
        is_control = name == control
        has_room = (not is_control) and bool(k40) and m40 >= 1.0
        rows.append((name, is_control, m5, min(k5) if k5 else float("nan"), m40, mf5, has_room,
                     sum(on5) / len(on5) if on5 else float("nan")))
        if has_room:
            room.append((name, m5, min(k5), m40, mf5))
    lines.append(f"{'scenario':<14}{'type':<7}{'5 reports':>10}{'worst draw':>12}{'40 reports':>12}"
                 f"{'whole@5':>9}{'switch on@5':>13}  room?")
    for name, ctl, m5, w5, m40, mf5, hr, on in rows:
        lines.append(f"{name:<14}{'known' if ctl else 'new':<7}{m5:>+9.2f} {w5:>+11.2f} {m40:>+11.2f} {mf5:>+8.2f}"
                     f"{(100 * on if use_switch else 100):>11.0f}%   {'yes' if hr else '-'}")
    half = [x for x in room if x[1] >= 0.5 * x[3]]
    t1 = len(half) >= 4
    t2 = bool(room) and all(x[2] >= 0 for x in room)
    ctl = [r for r in rows if r[1]]
    t3 = bool(ctl) and ctl[0][2] >= -0.3
    ratios = [x[1] / x[4] for x in room if x[4] > 0]
    t4 = bool(ratios) and st.median(ratios) >= 0.7
    mark = lambda ok: "PASS" if ok else "FAIL"
    worst = min([x[2] for x in room]) if room else float("nan")
    lines += ["",
              f"T1 A few reports are enough : {mark(t1)}  ({len(half)} of {len(room)} room scenarios reach half "
              f"of the 40-report gain; need >= 4)",
              f"T2 Reliable                 : {mark(t2)}  (worst single draw at 5 reports in room scenarios: "
              f"{worst:+.2f} dB; need >= 0, i.e. never worse than no adaptation)",
              f"T3 Safe (known condition)   : {mark(t3)}  ({ctl[0][2] if ctl else float('nan'):+.2f} dB; need >= -0.30)",
              f"T4 Partial (ARL) is enough  : {mark(t4)}  (median ARL/whole ratio "
              f"{st.median(ratios) if ratios else float('nan'):.2f}; need >= 0.70)"]
    return lines, (t1, t2, t3, t4)


def verdict(results, control, rehearsal):
    head = ["REHEARSAL ONLY - NOT A RESULT (tiny run to check that everything works)\n" if rehearsal else "",
            "FEW-SHOT STUDY - VERDICT (tests written before the run)", "=" * 72,
            "Gains in dB on held-out samples, mean over draws. 'whole@5' = whole model with 5 reports.",
            f"MAIN METHOD = adapt only if the frozen DL error on the reports > {SWITCH} (switch decided 27 Nov "
            "before the run).", ""]
    main_lines, (t1, t2, t3, t4) = _section(results, control, True)
    abl_lines, _ = _section(results, control, False)
    if t1 and t2 and t3 and t4:
        overall = "OVERALL: ALL PASS -> go: start writing the paper."
    elif t1 and t2:
        overall = "OVERALL: T1+T2 pass -> still a paper, with one weakness to fix (see failed test)."
    else:
        overall = "OVERALL: T1 or T2 failed -> the 'few reports' claim does not hold: thesis only."
    text = head + ["--- MAIN METHOD (with switch) ---"] + main_lines + ["", overall, "",
                   "--- FOR COMPARISON: always adapt (no switch) ---"] + abl_lines
    return "\n".join(text) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=NEW + "," + CONTROL)
    ap.add_argument("--control", default=CONTROL)
    ap.add_argument("--ks", default="1,2,5,10,20,40")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--full-at", default="5")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--out", default="week4_fewshot_study.json")
    ap.add_argument("--verdict", default="VERDICT.txt", help='file for the T1-T4 summary; "" = do not write one')
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tiny", action="store_true", help="testing only")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t_start = time.time()
    n_pool, n_skip, n_ho = (6, 0, 2) if a.tiny else (40, 10, 50)
    ks = [int(k) for k in a.ks.split(",")]
    full_at = [int(k) for k in a.full_at.split(",")] if a.full_at else []
    out = RESULTS_DIR / a.out

    two = TwoHead(load_base_model(dev)).to(dev).eval()
    pristine = copy.deepcopy(two.m.state_dict())
    named = dict(two.m.named_parameters())
    arl = [named[n] for n in named if n.startswith("arl.")]
    full = [named[n] for n in named if not n.startswith("denoiser.")]

    done = json.loads(out.read_text())["results"] if out.exists() else []
    done_names = {f"{r['cm']}-{r['ds_ns']}-{r['ms']}" for r in done}
    results = list(done)
    if done_names:
        print(f"resuming: already done {sorted(done_names)}", flush=True)

    for spec in a.only.split(","):
        if spec in done_names:
            continue
        cm, ds, ms = spec.split("-")
        ds, ms = int(ds), int(ms)
        t_sc = time.time()
        hist, dl, _ = load_scenario(cm, ds, ms, "gen", 0, n_pool + n_skip + n_ho)
        noisy = add_vanilla_noise(hist, a.snr, seed=4321)
        xs = [to_sep(noisy[i:i + 1]).to(dev) for i in range(len(noisy))]
        dls = [to_sep(dl[i:i + 1]).to(dev) for i in range(len(dl))]
        ho = slice(n_pool + n_skip, None)
        two.m.load_state_dict(pristine)
        frozen = mean_dl(two, xs[ho], dls[ho])
        row = {"cm": cm, "ds_ns": ds, "ms": ms, "frozen_dl": frozen, "runs": []}
        print(f"\n[{spec}] frozen held-out DL {frozen:.4f} ({db(frozen):+.2f} dB)", flush=True)
        for d in range(a.draws):
            order = list(range(n_pool))
            random.Random(100 + d).shuffle(order)
            for k in ks:
                kinds = [("arl", arl, 1e-4)] + ([("full", full, 3e-5)] if k in full_at else [])
                for kind, params, lr in kinds:
                    t0 = time.time()
                    labelled = order[:min(k, n_pool)]
                    two.m.load_state_dict(pristine)            # frozen error ON THE REPORTS (for the switch)
                    rep_err = mean_dl(two, [xs[i] for i in labelled], [dls[i] for i in labelled])
                    adapt(two, pristine, params, lr, xs, dls, labelled, len(labelled), a.steps, a.chunk)
                    final = mean_dl(two, xs[ho], dls[ho])
                    g = db(frozen) - db(final)
                    row["runs"].append({"draw": d, "k": k, "kind": kind, "gain_db": g, "final_dl": final,
                                        "labelled": labelled, "frozen_err_on_reports": rep_err})
                    print(f"  draw {d} k={k:2d} {kind:4s}: gain {g:+.2f} dB  ({time.time() - t0:.0f} s)", flush=True)
        two.m.load_state_dict(pristine)
        results = [r for r in results if f"{r['cm']}-{r['ds_ns']}-{r['ms']}" != spec] + [row]
        out.write_text(json.dumps({"settings": vars(a), "results": results}, indent=2))
        print(f"  saved after {spec} ({(time.time() - t_sc) / 60:.1f} min)", flush=True)
        if dev.type == "cuda" and len(results) == 1:
            print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

    if a.verdict:          # --verdict "" skips the T1-T4 summary (the confirmation test, experiment 14, has its own rule)
        text = verdict(results, a.control, a.rehearsal)
        (RESULTS_DIR / a.verdict).write_text(text, encoding="utf-8")
        print("\n" + text)
    print(f"saved {out}" + (f" and {a.verdict}" if a.verdict else "") + f" | total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
