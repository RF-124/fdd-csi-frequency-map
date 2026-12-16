"""
Gate A, first run: cosine between UL-error and DL-error gradients (11 scenarios) with the 3-folder UL head.
Output: results/week3_gate_a.json. GPU ~15 min.
All command-line options of fdd_freqmap/gate_a_alignment.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv += ['--ckpt', 'ul_head_stage1.pt', '--out', 'week3_gate_a.json']
from fdd_freqmap.gate_a_alignment import main  # noqa: E402

if __name__ == "__main__":
    main()
