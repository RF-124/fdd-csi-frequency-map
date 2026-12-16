"""
Gate B: oracle headroom (adapt with TRUE DL labels on 50 samples, score on 50 held-out).
Output: results/week3_gate_b.json. GPU ~60 min.
All command-line options of fdd_freqmap/gate_b_oracle.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.gate_b_oracle import main  # noqa: E402

if __name__ == "__main__":
    main()
