"""
Stage 3 on all 11 scenarios: adapt the ARL with ONLY the uplink error, score the downlink.
(In our run this was paused after one scenario; the reported Stage 3 numbers come from 08.)
Output: results/week4_stage3_ul.json. GPU ~70 min.
All command-line options of fdd_freqmap/stage3_ul_proxy.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv += ['--subsets', 'arl_all']
from fdd_freqmap.stage3_ul_proxy import main  # noqa: E402

if __name__ == "__main__":
    main()
