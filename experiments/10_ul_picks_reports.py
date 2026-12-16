"""
Can the free uplink choose WHICH samples to request DL reports for? UL-picked vs 3 random draws.
Output: results/week4_ul_picks_reports.json. GPU ~48 min.
All command-line options of fdd_freqmap/fewshot_select.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.fewshot_select import main  # noqa: E402

if __name__ == "__main__":
    main()
