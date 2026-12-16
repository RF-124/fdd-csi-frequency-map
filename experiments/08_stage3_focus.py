"""
Stage 3 focus (the reported Stage 3 result): B-100 and A-200, whole ARL.
Run 1: adapt with ONLY the uplink error. Run 2: the oracle (true DL) on the same samples = ceiling.
Output: results/week4_stage3_focus_ul.json and results/week4_stage3_focus_dl.json. GPU ~26 min.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.stage3_ul_proxy import main  # noqa: E402

BASE = [sys.argv[0], "--subsets", "arl_all", "--only", "B-100-10,A-200-10"] + sys.argv[1:]

if __name__ == "__main__":
    for signal in ("ul", "dl"):
        print(f"\n{'=' * 30} RUN: signal = {signal.upper()} {'=' * 30}", flush=True)
        sys.argv = BASE + ["--signal", signal, "--out", f"week4_stage3_focus_{signal}.json"]
        main()
