"""
Few-shot pilot: k = 1, 5, 20 DL reports, plain vs + free uplink (hybrid), B-100 and A-200.
Output: results/week4_fewshot_pilot.json. GPU ~36 min.
All command-line options of fdd_freqmap/fewshot_labels.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.fewshot_labels import main  # noqa: E402

if __name__ == "__main__":
    main()
