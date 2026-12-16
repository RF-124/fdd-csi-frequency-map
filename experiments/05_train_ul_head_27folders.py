"""
Train the UL head on all 27 training conditions (removes the Gate A confound).
Output: checkpoints/ul_head_all27.pt, results/week3_stage1b_all27_summary.json. GPU ~22 min.
All command-line options of fdd_freqmap/stage1b_ul_head_all27.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.stage1b_ul_head_all27 import main  # noqa: E402

if __name__ == "__main__":
    main()
