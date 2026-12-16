"""
Forward-only: (1) label-free detection of failures, (2) error split UL->UL vs UL->DL.
Output: results/week5_detect_decompose.json. GPU ~12 min.
All command-line options of fdd_freqmap/detect_decompose.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.detect_decompose import main  # noqa: E402

if __name__ == "__main__":
    main()
