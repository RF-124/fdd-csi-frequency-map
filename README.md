# Learned FDD CSI Predictors Memorize the Frequency Map

Code and results for **“Learned FDD CSI Predictors Memorize the Frequency Map: Why Uplink Signals Cannot Fix Them, and How Far a Few Downlink Reports Go”** (preprint: *link to be added*).

Deep-learning predictors of downlink CSI in FDD systems predict the future downlink from the past uplink. They generalize poorly to new propagation conditions. Using the public [CSI-4CAST](https://github.com/AI4OPT/CSI-4CAST) benchmark, this repository shows **where** they fail, **why** free uplink signals cannot fix it, and **how** a handful of downlink reports can.

## Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **The failure is in the uplink→downlink frequency mapping, not in time forecasting.** For the three strongest learned predictors (CSI-4CAST, LLM4CP, RNN), the FDD error at an untrained delay spread *between* two trained values (200 ns, between 100 and 300 ns) is worse than at both trained neighbors in **87–100 %** of matched conditions (median **+0.6 NMSE**). Their TDD (same-band) twins change by **< 0.01**, and untrained user speeds interpolate smoothly. | `analysis/analyze_published.py` on the authors' published results (5 learned architectures, 510 conditions × 6 SNRs); within-model check with our UL head (`experiments/11_detect_and_error_split.py`) |
| 2 | **Free uplink signals cannot repair or detect it.** Four pre-registered tests: UL-only test-time adaptation (+0.37 / +0.70 dB, only 10–16 % of the oracle with true DL), UL + few DL reports (≤ +0.2 dB extra), UL-chosen reports (no better than random), label-free detection (catches 16–22 % of failures). | `experiments/08`, `09`, `10`, `11` |
| 3 | **A handful of downlink reports can reduce it.** Adapting only the input re-weighting layers (ARL, 37 % of the parameters) with **5 DL reports** recovers **58–96 %** of the 40-report gain in the frequency-mapping failures of the main study, with every draw improving; a simple switch keeps a known condition safe (0.00 dB vs −1.48 dB without). A **pre-registered confirmation on 6 fresh scenarios** passed: **77–101 %** of the 40-report gain (+2.1 to +4.8 dB), all 18 draws positive. It survives realistic reports: noisy or 300×-compressed reports keep **99–102 %** of the gain. **Limits:** the error after adaptation stays well above in-distribution accuracy (NMSE 0.58–1.09 vs a median of 0.17 in the training conditions), reports do **not** help time failures (very high speed), and the link gains less than the NMSE suggests: the spectral efficiency rises by +0.04 to +0.90 bit/s/Hz in 6 of the 9 frequency-mapping failures but falls by 0.15–0.35 bit/s/Hz in the 3 CDL-A scenarios at 400 ns (an additional evaluation, not pre-registered). | `experiments/12_fewshot_study.py`, `13_realistic_reports.py`, `14_confirm_repair.py`, `15_spectral_efficiency.py` |

<p align="center"><img src="figures/fig1_delay_spread.png" width="85%"></p>
<p align="center"><em>Published CSI-4CAST results: FDD error (solid) spikes at untrained delay spreads, including 200 ns between the trained 100 and 300 ns; TDD error (dashed) stays flat. Grey = trained delay spreads.</em></p>

<p align="center"><img src="figures/fig3_reports.png" width="85%"></p>
<p align="center"><em>Gain from adapting only the ARL with k downlink reports (mean of 3 draws).</em></p>

## Repository layout

```
fdd-csi-frequency-map/
├── fdd_freqmap/            the method and experiment code (a Python package)
│   ├── paths.py            finds the CSI-4CAST checkout; results/ and checkpoints/ locations
│   ├── common.py           data loading (incl. the future uplink), the two-head model, exact chunked gradients
│   ├── safe_load.py        loads the published checkpoints under PyTorch >= 2.6 with the safety check ON
│   ├── stage1_train_ul_head.py, stage1b_ul_head_all27.py    UL-head training (3 / 27 training conditions)
│   ├── gate_a_alignment.py, gate_b_oracle.py               feasibility gates (gradient alignment, oracle headroom)
│   ├── stage3_ul_proxy.py                                   UL-only test-time adaptation (and its oracle)
│   ├── fewshot_labels.py, fewshot_select.py                 few-report pilot (+ free UL), UL-chosen reports
│   ├── detect_decompose.py                                  label-free detection + UL->UL vs UL->DL error split
│   ├── fewshot_study.py, fewshot_realistic.py               the main few-report study, realistic reports
│   ├── confirm_repair.py                                    pre-registered confirmation on 6 fresh scenarios
│   ├── spectral_efficiency.py                               spectral efficiency of the 5-report repair (additional)
├── experiments/            one runnable script per experiment, numbered in the order they were run
├── analysis/               published-results analysis, reproduction check, figures (CPU only)
├── results/                every result file behind the paper (JSON / CSV / VERDICT*.txt)
├── figures/                figures made by analysis/make_figures.py (figures/paper/: vector PDFs sized for the paper)
├── tables/                 the paper's tables as LaTeX, made by analysis/make_tables.py
├── checkpoints/            the two trained UL heads (1.8 MB each)
├── docs/EXPERIMENT_LOG.md  every experiment with its pre-registered rule, outcome and files
├── docs/tested_environment.txt
└── tools/                  download_data.py (data, weights, stats); smoke_test.py (quick check of all experiments);
                            gpu_runner.py (optional job queue)
```

## Setup

1. **Clone CSI-4CAST next to this repository** (the code finds it automatically; or set the environment variable `CSI4CAST_ROOT`):
   ```
   some_folder/
   ├── CSI-4CAST/                 git clone https://github.com/AI4OPT/CSI-4CAST
   └── fdd-csi-frequency-map/     this repository
   ```
   Placing this repository *inside* the CSI-4CAST folder also works.
2. **Python environment.** Create a Python 3.12 environment, install PyTorch for your machine (pytorch.org; we used 2.6.0 with CUDA 12.4), then `pip install -r requirements.txt`. With conda:
   ```
   conda create -n csi python=3.12 -y
   conda activate csi
   pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```
   (Use `.../whl/cpu` instead of `cu124` on a machine without an NVIDIA GPU. On Linux, the CSI-4CAST `env.yml` followed by `pip install -r requirements.txt` is an untested alternative.) All our runs used Python 3.12 and PyTorch 2.6.0 on Windows 11 (`docs/tested_environment.txt`).
3. **Data, weights and statistics** from the authors' [Hugging Face page](https://huggingface.co/CSI-4CAST): follow the CSI-4CAST instructions, or run `python tools/download_data.py` (use `--dry-run` first; needs about 70 GB of free disk with the 27 training folders, much less with `--skip-train`). Needed: FDD weights, normalization statistics, the 27 training folders (only for UL-head training), the 27 regular test folders (only for the reproduction), and 17 generalization folders (11 for experiments 03–13, 6 more for experiment 14).
4. **Check:** `python experiments/00_check_setup.py`.

Hardware: everything runs on a laptop GPU with 4 GB (RTX 3050 Ti). Gradients through the 38.6 M-parameter model fit because the antennas are processed in small chunks after the normalizer statistics are fixed, which gives *exactly* the same gradients (see `fdd_freqmap/common.py`).

## Reproducing the paper

The `results/` folder already holds every number used in the paper. Without any data download, the CSI-4CAST checkout already contains the authors' published result files, so the whole diagnosis (Fig. 1, Fig. 2, Table II), all figures and all tables can be regenerated on a CPU in seconds. Figure and table numbers below are those of the paper (the figure *files* are numbered differently: `fig5_error_split` is Fig. 3, `fig3_reports` is Fig. 4, `fig4_realistic` is Fig. 5). To regenerate everything:

| Paper item | Script | GPU time (RTX 3050 Ti) | Output in `results/` |
|---|---|---|---|
| Setup check | `experiments/00_check_setup.py` | – | – |
| Reproduction of the published CSI-4CAST FDD result (−5.69 vs −5.70 dB; Section III) | `experiments/01_reproduce_csi4cast_fdd.py`, then `analysis/compare_reproduction.py` | ~60 min | `week2_job139_vs_published.csv` |
| Fig. 1, Fig. 2, Table II (diagnosis) | `analysis/build_published_table.py` → `analysis/analyze_published.py` | CPU, seconds | `published_generalization_all.csv`, `published_bump_stats.csv` |
| UL head (3 conditions; first version) | `experiments/02_train_ul_head_3folders.py` | ~12 min | `week3_stage1_summary.json` |
| Gate A (first run, confounded) | `experiments/03_gate_a_first_run.py` | ~15 min | `week3_gate_a.json` |
| Gate B (oracle headroom) | `experiments/04_gate_b_oracle.py` | ~60 min | `week3_gate_b.json` |
| UL head (27 conditions; used everywhere after) | `experiments/05_train_ul_head_27folders.py` | ~22 min | `week3_stage1b_all27_summary.json` |
| Gate A re-run (confound removed) | `experiments/06_gate_a_rerun.py` | ~15 min | `week3_gate_a_all27.json` |
| UL-only adaptation, all 11 scenarios (paused in our run; not used) | `experiments/07_stage3_ul_only_all.py` | ~70 min | – (stopped before saving; partial numbers in `docs/EXPERIMENT_LOG.md`) |
| UL-only adaptation vs oracle (Table IV, test a) | `experiments/08_stage3_focus.py` | ~26 min | `week4_stage3_focus_{ul,dl}.json` |
| Few reports + free UL (pilot; Table IV, test b) | `experiments/09_fewshot_pilot_hybrid.py` | ~36 min | `week4_fewshot_pilot.json` |
| UL-chosen reports (Table IV, test c) | `experiments/10_ul_picks_reports.py` | ~48 min | `week4_ul_picks_reports.json` |
| Detection + error split (Fig. 3, Table III; Table IV, test d) | `experiments/11_detect_and_error_split.py` | ~12 min | `week5_detect_decompose.json` |
| Few-report study (Fig. 4, Table V) | `experiments/12_fewshot_study.py` | ~5.2 h | `week4_fewshot_study.json`, `VERDICT.txt` (`week4_rehearsal.json` = 1-draw dress rehearsal) |
| Realistic reports (Fig. 5, Table VII) | `experiments/13_realistic_reports.py` | ~78 min | `week5_realistic_reports.json`, `VERDICT_realistic.txt` |
| Confirmation on 6 fresh scenarios (pre-registered; Table VI) | `experiments/14_confirm_repair.py` (`--verdict-only`: CPU) | ~80 min | `week6_confirm_repair.json`, `VERDICT_confirm.txt` |
| Spectral efficiency of the 5-report repair (additional evaluation, not pre-registered; Table VIII) | `experiments/15_spectral_efficiency.py` (`--summary-only`: CPU) | ~92 min | `spectral_efficiency_k5.json` |
| All figures | `analysis/make_figures.py` (add `--paper` for vector PDFs at IEEE column width) | CPU, seconds | `figures/*.png`, `figures/paper/*.pdf` |
| All tables (LaTeX) | `analysis/make_tables.py` | CPU, seconds | `tables/*.tex` |

**Quick check without the full compute:** `python tools/smoke_test.py` runs every experiment end to end on a handful of samples (CPU is fine). Its output goes to a scratch folder in the system temp directory, so `results/` and `checkpoints/` are never overwritten; the numbers it prints are meaningless. The same is possible by hand: set `FDD_RESULTS_DIR` and `FDD_CKPT_DIR` to a scratch folder and add `--tiny --device cpu` (experiments 07–13) or small settings (02–06; see `SMALL` in `tools/smoke_test.py`).

## Method notes

- **The authors' code is never modified.** It is imported from the separate CSI-4CAST checkout; our additions live in `fdd_freqmap/`.
- **Pre-registered decisions.** Each experiment's pass/fail rule was written into its module docstring before it was run; `docs/EXPERIMENT_LOG.md` lists every rule and outcome, including the ideas that failed. The analysis of the published results is exploratory and labeled as such.
- **Fair evaluation.** Adaptation always uses some samples and is scored on different, held-out samples of the same scenario; recipes (steps, learning rates) are fixed in advance, never tuned on test data.
- **Safe checkpoint loading.** PyTorch's `weights_only` safety check stays on; only the seven plain settings classes stored in the published checkpoints are allow-listed (`fdd_freqmap/safe_load.py`).

## License and credit

Apache License 2.0 (see `LICENSE`). This work builds on **CSI-4CAST** (Apache-2.0); see `NOTICE`, and please cite their paper:
S. Cheng *et al.*, “CSI-4CAST: A Hybrid Deep Learning Model for CSI Prediction with Comprehensive Robustness and Generalization Testing,” IEEE TMLCN, 2026 ([arXiv:2510.12996](https://arxiv.org/abs/2510.12996)).

## Citation

See `CITATION.cff` (to be completed with the preprint details).
