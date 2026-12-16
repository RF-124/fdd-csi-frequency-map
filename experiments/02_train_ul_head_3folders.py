"""
Train the UL head on 3 training folders only (first version; used by the first Gate A run).
Output: checkpoints/ul_head_stage1.pt, results/week3_stage1_summary.json. GPU ~12 min.
All command-line options of fdd_freqmap/stage1_train_ul_head.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.stage1_train_ul_head import main  # noqa: E402

if __name__ == "__main__":
    main()
