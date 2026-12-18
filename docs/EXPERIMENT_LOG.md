# Experiment log

Every experiment behind the paper, in the order it was run, with the decision rule that was written **before** the run and the outcome. Failed ideas are kept on purpose: they are part of the argument (Section “Why free uplink signals cannot help” of the paper).

Conventions used throughout:

- **Scenario names** are `channel model - delay spread (ns) - speed (m/s)`, e.g. `A-200-10`. Channel models A, B, C are non-line-of-sight; D, E are line-of-sight. CSI-4CAST was trained on models A, C, D × delay spreads 30, 100, 300 ns × speeds 1, 10, 30 m/s (27 conditions). Anything else is *new*.
- **Error** is NMSE (normalized mean squared error); **gain** is the drop in held-out DL error in dB (positive = better). Model input is the noisy past uplink at 10 dB SNR unless stated otherwise.
- **Fair evaluation:** adaptation samples and scoring samples never overlap. In the few-report studies: pool = samples 0–39 (reports are drawn from here), samples 40–49 unused, held-out = samples 50–99.
- **ARL** = the Adaptive Re-weighting Layers of CSI-4CAST (14.4 M of 38.6 M parameters, 37 %). “Adapting the ARL” means only these weights change.
- **Oracle** = adapting with the true future downlink of 40–50 samples: an upper bound, not a usable method.

| # | Experiment | Script | Outcome |
|---|---|---|---|
| 0 | Phase 1 (before this repository): model selection / routing | – | gap 0.64 dB; routing fails on new channel models → motivated adaptation |
| 1 | Reproduce the published CSI-4CAST FDD result | `01` | **PASS** (−5.69 vs −5.70 dB) |
| 2 | Train the UL head (3 conditions) | `02` | done (UL error −9.5 dB) |
| 3 | Gate A: do UL and DL gradients agree? | `03` | provisional pass, **confounded** |
| 4 | Gate B: is there room to improve? (oracle) | `04` | **PROCEED** (+2.35 / +5.28 dB where the model fails) |
| 5 | Retrain the UL head on all 27 conditions | `05` | done (confound removed) |
| 6 | Gate A re-run | `06` | weak (0.054), A-400 misaligned |
| 7 | UL-only adaptation, all 11 scenarios | `07` | paused after 1 scenario (not used) |
| 8 | UL-only adaptation vs oracle (best case) | `08` | **FAIL** (+0.37 dB; rule needed ≥ +0.5) |
| 9 | Few DL reports + free UL (pilot) | `09` | reports work; free UL adds nothing (**FAIL** of rule 2) |
| 10 | Let the UL choose which reports to request | `10` | **FAIL** (0 of 3; worse than random) |
| 11 | Label-free detection + error split | `11` | detection **FAIL**; error split **PASS** |
| 12 | Main few-report study (8 scenarios, switch) | `12` | T1 **FAIL** (technicality), T2–T4 **PASS** |
| 13 | Realistic (noisy / compressed) reports | `13` | R1–R3 **PASS** |
| 14 | Confirmation on 6 fresh scenarios (pre-registered) | `14` | C1–C2 **PASS** |
| 15 | Spectral efficiency of the 5-report repair (additional, not pre-registered) | `15` | no rule; SE up in 6 of 9 failures, down in the 3 CDL-A cases at 400 ns |
| – | Published-results analysis (exploratory) | `analysis/` | strong effect for 3 of 5 models |

---

## 0. Phase 1 (context; code not in this repository)

- **Idea:** pick the best of several predictors per condition (“select”).
- **Result:** the best possible selection gains only 0.64 dB (0.556 dB debiased), and routing fails under new channel models. This motivated the switch to *adapting* one model (“adapt, don't select”).

## 1. Reproduction of the published CSI-4CAST FDD result (week 2)

- **Script:** `experiments/01_reproduce_csi4cast_fdd.py`, then `analysis/compare_reproduction.py`.
- **Question:** does our setup reproduce the authors' numbers?
- **Result:** 162/162 regular test scenarios, 59.6 min. Mean NMSE −5.69 dB (ours) vs −5.70 dB (published); mean spectral efficiency 7.927 vs 7.928 bps/Hz. Per scenario: median |difference| 0.019 dB, max 0.388 dB, correlation 0.9997, all within sampling noise.
- **Three fixes were needed, none in the authors' code:** missing packages; PyTorch ≥ 2.6 refuses the checkpoints (solved by allow-listing exactly 7 settings classes, safety check stays on, `fdd_freqmap/safe_load.py`); out of GPU memory (their test leaves gradient tracking on; our wrapper turns it off, same predictions).
- **File:** `results/week2_job139_vs_published.csv`.

## 2. UL head, 3 training conditions (Stage 1)

- **Script:** `experiments/02_train_ul_head_3folders.py`.
- **What:** a second output head that predicts the future *uplink* from the frozen model's features, so that the free future uplink can be compared with a prediction. The DL output is unchanged (checked: difference 0).
- **Result:** 2,700 training samples from 3 folders, 12 min. Held-out UL error 0.910 → 0.113 (−9.5 dB); no-prediction baseline 1.78; published DL head 0.206.
- **File:** `results/week3_stage1_summary.json`, `checkpoints/ul_head_stage1.pt`.

## 3. Gate A, first run: do UL and DL gradients point the same way?

- **Script:** `experiments/03_gate_a_first_run.py`.
- **Rule (before):** median cosine between the UL-error gradient and the DL-error gradient > 0.2, and weaker for larger delay spreads (prediction H1).
- **Result:** median cosine about +0.25 to +0.29 for all 5 parameter subsets, but alignment *increased* with delay spread (opposite to H1).
- **Verdict:** provisional pass, **confounded**: the UL head had seen only 3 conditions and was poor elsewhere (UL error 2.24 at A-300). Fixed in experiments 5–6.
- **File:** `results/week3_gate_a.json`.

## 4. Gate B: is there room to improve? (oracle headroom)

- **Script:** `experiments/04_gate_b_oracle.py`.
- **Rule (before):** proceed if adapting with true DL labels gains > 2 dB in at least 2 of 4 scenarios.
- **Result (held-out gain, ARL norms / whole ARL / whole model):**

| Scenario | Frozen error | ARL norms | Whole ARL | Whole model |
|---|---|---|---|---|
| A-400-10 | 2.72 | +1.05 | +5.28 | +7.66 |
| A-30-10 (known) | 0.25 | +0.10 | +0.16 | +0.47 |
| B-100-10 | 1.35 | +0.69 | +2.35 | +2.86 |
| A-100-45 | 0.87 | +0.32 | +0.49 | +0.62 |

- **Verdict:** **PROCEED** with the whole ARL. Big room exists where the model fails; almost none where it already works or at very high speed.
- **File:** `results/week3_gate_b.json`.

## 5. UL head, all 27 training conditions (Stage 1b)

- **Script:** `experiments/05_train_ul_head_27folders.py`.
- **Result:** on the same 540 validation samples, UL error 0.177 (new) vs 0.527 (old head). Big fixes at 300 ns (A-300-10: 2.16 → 0.085). The new UL head is now about as accurate as the published DL head in every condition, so the Gate A confound is removed. This head is used in every later experiment.
- **File:** `results/week3_stage1b_all27_summary.json`, `checkpoints/ul_head_all27.pt`.

## 6. Gate A re-run with the 27-condition UL head

- **Script:** `experiments/06_gate_a_rerun.py` (identical settings).
- **Result:** median cosine for the whole ARL fell from 0.251 to **0.054**; the large-delay-spread “surprise” vanished (A-400: +0.94 → −0.37). Still aligned at B-100 (+0.81), E-100, A-200.
- **Verdict:** bottom of the “weak but usable” band → continue with low expectations. Key clue: at A-400 the UL is predicted well (0.25) while the DL is very wrong (2.4), so the DL failure is in the UL→DL frequency jump, which a same-band UL error cannot see.
- **File:** `results/week3_gate_a_all27.json`.

## 7. UL-only adaptation on all 11 scenarios (not completed)

- **Script:** `experiments/07_stage3_ul_only_all.py`.
- **Status:** started, then paused after the first scenario to run the cheaper focused test (8). Partial result at A-30-10 (known condition): the UL check improved +1.56 dB but the held-out DL got **worse** (−0.68 dB). Not used in the paper. The run was stopped before its result file was written, so only these partial numbers are recorded; the script is kept for completeness.

## 8. UL-only adaptation vs oracle, best-case scenarios (Stage 3 focus)

- **Script:** `experiments/08_stage3_focus.py` (UL signal, then the oracle on the same splits).
- **Method:** adapt the ARL using only the free future-UL error (samples 0–39), stop at the best UL error on samples 40–49 (label-free; “step 0” allowed as a safety brake), score DL on 50–99.
- **Rule (before):** B-100 DL gain ≥ +1 dB = potential; +0.5 to +1 = weak; < +0.5 = little potential.
- **Result (held-out DL gain):**

| Scenario | UL-only (selected step) | UL-only (best step, hindsight) | Oracle (true DL) |
|---|---|---|---|
| B-100-10 | **+0.37** | +0.60 | +2.32 |
| A-200-10 | **+0.70** | +0.91 | +7.18 |

- **Verdict:** **FAIL** (+0.37 < +0.5). The free UL reaches only 10–16 % of the oracle. Oracle runs make the UL *worse* while the DL improves: beyond the first steps the two fixes point different ways.
- **Files:** `results/week4_stage3_focus_ul.json`, `results/week4_stage3_focus_dl.json`.

## 9. Few DL reports, with and without the free UL (pilot)

- **Script:** `experiments/09_fewshot_pilot_hybrid.py`.
- **Method:** adapt the ARL on k true DL reports (k = 1, 5, 20), alone (“dl”) or plus the free UL error of all 40 pool samples (“hybrid”); fixed 30 steps, learning rate 1e-4.
- **Rules (before):** (1) k = 5 reaches ≥ 50 % of the 40-label oracle gain in both scenarios; (2) hybrid beats dl by ≥ 0.5 dB at k = 1 or 5 in both.
- **Result (gain dB, dl / hybrid):**

| Scenario | k = 1 | k = 5 | k = 20 | Oracle (40) |
|---|---|---|---|---|
| B-100-10 | +0.22 / +0.25 | +1.17 / +1.35 | +2.08 / +1.74 | +2.32 |
| A-200-10 | +2.53 / +2.73 | +4.51 / +4.52 | +4.83 / +5.02 | +7.18 |

- **Verdict:** rule 1 **PASS** (50.4 % and 63 %); rule 2 **FAIL** (differences 0.0–0.2 dB). The free UL does not save reports. One draw only, so k = 1 is noisy.
- **File:** `results/week4_fewshot_pilot.json`.

## 9b. Dress rehearsal of the main study

- Same script as experiment 12 on A-200 and A-30 with one draw, to check run time, memory and crash recovery (~13 min per scenario per draw, peak 2.3 GB). It showed that adapting a model that already works *hurts* (A-30: −0.99 dB at k = 5), which led to the switch. Not a test.
- **File:** `results/week4_rehearsal.json`.

## 10. Let the free UL choose which samples to request reports for

- **Script:** `experiments/10_ul_picks_reports.py`.
- **Method:** request reports for the samples with the largest frozen UL error vs 3 random draws; k = 1, 2, 5.
- **Rule (before):** UL-picked beats the random mean by ≥ 0.5 dB at k = 1 or 2 in ≥ 2 of 3 scenarios, and is never below the worst random draw.
- **Result (gain dB, UL-picked vs random mean):**

| Scenario | k = 1 | k = 2 | k = 5 |
|---|---|---|---|
| B-100-10 | −0.42 vs +0.37 | +0.33 vs +0.42 | +1.41 vs +1.21 |
| A-200-10 | −0.80 vs +1.74 | +0.28 vs +1.85 | +4.31 vs +4.25 |
| A-400-10 | +3.18 vs +3.34 | +3.73 vs +3.89 | +3.96 vs +4.50 |

- **Verdict:** **FAIL** (0 of 3; below the worst random draw 3 times). Per-sample rank correlation between UL error and DL error is about zero (+0.04, −0.26, −0.08). Positive side result: with 5 *random* reports, all 9 draws improved.
- **File:** `results/week4_ul_picks_reports.json`.

## 11. Label-free detection and the error split

- **Script:** `experiments/11_detect_and_error_split.py` (forward passes only, 12 min).
- **Data:** 1,910 test samples (810 familiar, 1,100 new); 595 are “bad” (DL error > 0.54).
- **Rule D (before):** a label-free detector (primary: k-nearest-neighbor feature distance to the training set, threshold at the 95th percentile of training samples) reaches AUROC ≥ 0.80, catches ≥ 70 % of bad samples, and false-alarms ≤ 20 % on familiar ones.
- **Result D:** **FAIL**. kNN: AUROC 0.64, catches 16 %, false alarms 3 %. Secondary detectors: UL error AUROC 0.82 but catches only 22 %; Mahalanobis 0.51; physical features 0.60. kNN flags B-100 only 4 % of the time.
- **Rule E (before):** familiar median DL/UL error ratio ≤ 2, and in ≥ 2/3 of the bad new scenarios the UL error stays < 0.54.
- **Result E:** **PASS**. Familiar ratio 1.35. New conditions (UL→UL vs UL→DL error): A-200 0.13 vs 1.75 (×13), A-400 0.24 vs 2.59 (×11), B-100 0.34 vs 1.36 (×4), A-100-3 0.06 vs 0.39 (×6). At high speed both are bad: A-100-45 0.69 vs 0.92.
- **Meaning:** in new delay spreads and channel models the *time* forecast still works; the *frequency* translation fails. This is invisible in the UL band, which explains experiments 8–10.
- **File:** `results/week5_detect_decompose.json` (also feeds Fig. 3 of the paper, file `fig5_error_split`).

## 12. Main few-report study

- **Script:** `experiments/12_fewshot_study.py` (5.2 h; crash-safe, resumes).
- **Design:** 8 scenarios (7 new + known A-30) × k ∈ {1, 2, 5, 10, 20, 40} × 3 random draws; ARL only (plus the whole model at k = 5); 30 steps, learning rate 1e-4 (ARL) / 3e-5 (whole model).
- **Switch (decided before the run):** adapt only if the frozen model's DL error on the k reports is above **0.54** (twice the published average error 0.27, taken from the CSI-4CAST paper, not from our test data). “Always adapt” is reported alongside.
- **Rules (before), evaluated on the switched method:** T1 a few reports are enough: in ≥ 4 “room” scenarios, 5 reports reach half of the 40-report gain. T2 reliable: no single 5-report draw in room scenarios is worse than no adaptation. T3 safe: known condition ≥ −0.3 dB. T4 the ARL is enough: median ARL/whole-model ratio ≥ 0.7.
- **Result (switched, gain dB):**

| Scenario | 5 reports | Worst draw | 40 reports | Whole model @5 | Switch on @5 |
|---|---|---|---|---|---|
| A-200-10 | **+4.25** | +3.58 | +5.27 | +5.41 | 100 % |
| A-400-10 | **+4.50** | +4.35 | +4.70 | +5.15 | 100 % |
| B-100-10 | **+1.21** | +0.83 | +2.07 | +1.23 | 100 % |
| A-100-45 | −0.20 | −0.38 | +0.33 | −0.23 | 67 % |
| A-50, A-100-3, E-100 | 0.00 | 0.00 | 0.00 | 0.00 | 0 % |
| A-30-10 (known) | **0.00** | 0.00 | 0.00 | 0.00 | 0 % |

- **Verdict:** T1 **FAIL** by the letter (only 3 room scenarios exist with the switch; all 3 reach half: 81 %, 96 %, 58 %, but the rule required 4). T2 **PASS** (worst draw +0.83 dB). T3 **PASS** (0.00 dB vs −1.48 dB when always adapting). T4 **PASS** (0.87).
- **Honest claim:** where the failure is the frequency jump and large, 5 DL reports reliably recover 58–96 % of the 40-report gain, every draw positive. We do **not** claim “a few reports are always enough”: without the switch, the two mild cases reach only 46–48 % (A-100-3: +1.81 of +3.81 dB; E-100: +0.46 of +1.01 dB). Reports do not help where the error is temporal (A-100-45). This narrow claim was formed after the run, so it was tested again on fresh scenarios (experiment 14).
- **Absolute error:** after 5 reports the held-out NMSE is still 0.73 / 0.97 / 1.03 (A-200 / A-400 / B-100), against a median of 0.17 over the training conditions: a large relative gain, not a return to in-distribution accuracy.
- **Files:** `results/week4_fewshot_study.json`, `results/VERDICT.txt`.

## 13. Realistic reports

- **Script:** `experiments/13_realistic_reports.py` (78 min).
- **Design:** as experiment 12 at k = 5 with the same draws and seeds; only the reports change; scoring is always against the true DL; the switch also sees only the realistic reports.
- **Report variants:** `noisy10` (true DL + estimation noise at 10 dB SNR; report error about −8 dB), `comp32` (keep the 32 strongest of 9,600 angle-delay coefficients per snapshot, 300× compression, in the spirit of 5G Type-II feedback; report error −9 to −13 dB), `comp16` (600×, stress case, not part of the rule).
- **Rules (before):** R1 noisy10 and comp32 each keep ≥ 70 % of the perfect-report gain (mean over A-200, A-400, B-100). R2 no draw in those scenarios is negative. R3 A-30 stays ≥ −0.3 dB for every variant.
- **Result (gain dB, perfect / noisy10 / comp32 / comp16):** A-200 +4.25 / +4.21 / +4.28 / +4.20; A-400 +4.50 / +4.50 / +4.49 / +4.46; B-100 +1.21 / +1.16 / +1.37 / +1.50; A-30 0.00 for all (switch off every draw).
- **Verdict:** R1 **PASS** (99 % and 102 %), R2 **PASS** (worst draw +0.79 dB), R3 **PASS**. Observation only: compressed reports were slightly better than perfect at B-100 in all 3 draws.
- **Files:** `results/week5_realistic_reports.json`, `results/VERDICT_realistic.txt`.

## 14. Confirmation of the repair on fresh scenarios (pre-registered)

- **Script:** `experiments/14_confirm_repair.py` (logic and rule in `fdd_freqmap/confirm_repair.py`; the pre-registration record is `docs/PREREG_confirm_repair.txt`). 80 min.
- **Why:** the claim of experiment 12 (“5 reports work for large frequency-mapping failures”) was formed after seeing 3 scenarios. This test checks it on scenarios never used before.
- **Scenarios (chosen by a rule from the diagnosis, before any result on them):** NLOS trained channel models (CDL-A, CDL-C) at the untrained 200 and 400 ns, at trained speeds, excluding the two used before: C-200-10, C-400-10, A-200-1, A-400-1, A-200-30, A-400-30. Data: 6 extra generalization folders (184 MB each).
- **Method:** identical to experiment 12 (same code), k = 5 and 40, 3 draws, ARL only, switch at 0.54.
- **Rule (before):** eligible = switch on in ≥ 2 of 3 draws at k = 5 and 40-report gain ≥ 1 dB (fewer than 3 eligible → inconclusive). C1: in ≥ ⅔ of eligible scenarios the 5-report gain is ≥ 50 % of the 40-report gain. C2: no 5-report draw negative. PASS = C1 and C2.
- **Result (gain dB with the switch; NMSE = held-out error):**

| Scenario | Frozen NMSE | 5 reports | Worst draw | 40 reports | Share | NMSE after 5 |
|---|---|---|---|---|---|---|
| C-200-10 | 1.05 | +2.11 | +1.97 | +2.75 | 77 % | 0.65 |
| C-400-10 | 1.75 | +2.74 | +2.70 | +2.73 | 101 % | 0.93 |
| A-200-1 | 1.74 | +4.78 | +4.58 | +4.92 | 97 % | 0.58 |
| A-400-1 | 2.40 | +4.01 | +3.95 | +4.12 | 97 % | 0.95 |
| A-200-30 | 1.55 | +2.88 | +2.74 | +3.29 | 87 % | 0.80 |
| A-400-30 | 2.41 | +3.46 | +3.32 | +3.76 | 92 % | 1.09 |

- **Verdict:** C1 **PASS** (6 of 6), C2 **PASS** (worst draw +1.97 dB) → **PASS**. The switch turned on in all 18 draws, and the diagnosis correctly predicted a failure in all 6 conditions (frozen NMSE 1.05–2.41, i.e. 6–14× the training-condition median of 0.17).
- **Limit (recorded, not part of the rule):** after 5 reports the NMSE is still 0.58–1.09 (0.56–1.01 with 40 reports): the reports cut the error by 2–5 dB but do not restore in-distribution accuracy. A few reports cannot re-learn the frequency map; consistent with the diagnosis.
- **Files:** `results/week6_confirm_repair.json`, `results/VERDICT_confirm.txt`.

## 15. Spectral efficiency of the 5-report repair (additional evaluation, not pre-registered)

- **Script:** `experiments/15_spectral_efficiency.py` (logic in `fdd_freqmap/spectral_efficiency.py`). 92 min (14 scenarios × 3 draws).
- **Why (added 18 Dec, after the paper's results):** the repair lowers the NMSE by 2–5 dB but leaves it at 0.58–1.09. Does that help the link?
- **Method:** the stored k = 5 ARL adaptations of experiments 12 and 14 re-run exactly (same data, noise seed, report samples and recipe). Every draw reproduced the stored held-out NMSE (largest difference 0.036 %). Scored by the authors' own SE metric (`src/cp/loss/loss.py`, `SELoss(SNR=10)` on the denormalized channels, as in their test): log2(1 + |hᴴĥ|² / (‖ĥ‖²σ²)), averaged over subcarriers, the 4 predicted steps, held-out samples 50–99 and 3 draws, i.e. the rate of a beamformer pointed along the predicted channel ĥ, evaluated on the true channel h. With the switch (switch off = frozen model). No pass/fail rule.
- **Result (SE in bit/s/Hz; gap closed = (SE after 5 − frozen) / (perfect − frozen)):**

| Scenario | Frozen NMSE | NMSE after 5 | SE frozen | SE after 5 | SE perfect CSI | Gap closed | Switch on |
|---|---|---|---|---|---|---|---|
| A-200-10 | 1.92 | 0.73 | 7.33 | 7.58 | 8.18 | 29 % | 3/3 |
| A-400-10 | 2.72 | 0.97 | 7.09 | 6.94 | 8.13 | −15 % | 3/3 |
| B-100-10 | 1.35 | 1.03 | 5.56 | 6.08 | 8.19 | 20 % | 3/3 |
| A-100-3 | 0.40 | 0.40 | 7.81 | 7.81 | 8.25 | 0 % | 0/3 |
| E-100-10 | 0.06 | 0.06 | 8.24 | 8.24 | 8.30 | 0 % | 0/3 |
| A-50-10 | 0.36 | 0.36 | 8.06 | 8.06 | 8.32 | 0 % | 0/3 |
| A-100-45 | 0.87 | 0.91 | 6.83 | 6.85 | 8.06 | 2 % | 2/3 |
| A-30-10 | 0.25 | 0.25 | 7.92 | 7.92 | 8.08 | 0 % | 0/3 |
| C-200-10 | 1.05 | 0.65 | 6.54 | 7.43 | 8.34 | 50 % | 3/3 |
| C-400-10 | 1.75 | 0.93 | 5.50 | 6.06 | 8.26 | 20 % | 3/3 |
| A-200-1 | 1.74 | 0.58 | 7.41 | 7.73 | 8.25 | 38 % | 3/3 |
| A-400-1 | 2.40 | 0.95 | 7.23 | 7.01 | 8.20 | −23 % | 3/3 |
| A-200-30 | 1.55 | 0.80 | 7.44 | 7.48 | 8.28 | 5 % | 3/3 |
| A-400-30 | 2.41 | 1.09 | 7.11 | 6.76 | 8.14 | −34 % | 3/3 |

- **Reading:** in 6 of the 9 frequency-mapping failures the SE rises by +0.04 to +0.90 bit/s/Hz (5–50 % of the gap to perfect CSI). In the 3 CDL-A scenarios at 400 ns it falls by 0.15–0.35 bit/s/Hz (9 of the 27 failure draws end below the frozen model, all of them at 400 ns), although the NMSE improves there by 3.5–4.5 dB. This SE depends only on the direction of the predicted channel in each subcarrier, not on its magnitude or common phase, so the NMSE gains there come mainly from correcting what a beamformer does not use. Without the switch, the mild case A-100-3 would gain +0.23 bit/s/Hz and the known A-30 nothing (+0.00).
- **Files:** `results/spectral_efficiency_k5.json`; table `tables/table7_spectral_efficiency.tex` (made by `analysis/make_tables.py`).

## Published-results analysis (exploratory)

- **Scripts:** `analysis/build_published_table.py` → `analysis/analyze_published.py`; figures by `analysis/make_figures.py`.
- **Data:** the authors' released result files for 7 predictors (5 learned + Wiener filter + no-prediction), each trained separately for FDD (UL→DL) and TDD (same band, time only): 510 conditions × 6 SNRs = 42,840 rows.
- **Test:** at 200 ns (untrained, between the trained 100 and 300 ns), is the error worse than at **both** trained neighbors? 54 matched cases per model (models A, C, D × speeds 1, 10, 30 × 6 SNRs). Untrained speeds (3…27 m/s) are the built-in control.

| Model | FDD worse than both | Extra error FDD | Extra error TDD | FDD > TDD (paired) | Sign test p | Untrained speeds worse than both |
|---|---|---|---|---|---|---|
| CSI-4CAST | 98 % | +0.62 | +0.007 | 87 % | 2e-8 | 7 % |
| LLM4CP | 100 % | +0.62 | −0.002 | 100 % | 1e-16 | 10 % |
| RNN | 87 % | +0.58 | 0.000 | 89 % | 3e-9 | 7 % |
| STEMGNN | 69 % | +0.14 | −0.002 | 67 % | 0.02 | 7 % |
| CNN | 31 % | −0.01 | −0.005 | 54 % | 0.7 | 13 % |

- **Robustness (`results/published_robustness.csv`):** FDD worse than both neighbors at every SNR (76–80 %, +1.0 to +2.1 dB) vs TDD 38–40 % (−0.2 to −0.3 dB), 45 cases per SNR; all 17 speeds pooled 77 % vs 40 % (1,530 cases); each speed separately (90 cases) FDD 69–90 %, TDD 13–71 %, FDD above TDD at every speed; paired FDD bump > TDD bump in NLOS (CDL-A, C; 36 pairs) 100 % for four models (CNN 56 %), in LOS (CDL-D; 18 pairs) mixed: 61 / 100 / 67 / 0 / 50 %; Wiener filter flat (FDD median NMSE 1.05–1.15 at every delay spread). Per-speed and LOS rows added 4 Dec.
- **Caveats:** criteria were not written down in advance (we call it an analysis, not a test); CNN shows no effect and STEMGNN a weak one; the effect is weak for the line-of-sight model D; channel model B is a mixed shift (time and frequency both degrade); numbers are the authors' except CSI-4CAST, which we reproduced.
- **Files:** `results/published_generalization_all.csv`, `results/published_bump_stats.csv`, `results/published_robustness.csv`.
