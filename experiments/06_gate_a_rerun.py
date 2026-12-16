"""
Gate A re-run with the 27-condition UL head (identical settings; confound check).
Output: results/week3_gate_a_all27.json. GPU ~15 min.
All command-line options of fdd_freqmap/gate_a_alignment.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv += ['--ckpt', 'ul_head_all27.pt', '--out', 'week3_gate_a_all27.json']
from fdd_freqmap.gate_a_alignment import main  # noqa: E402

if __name__ == "__main__":
    main()
