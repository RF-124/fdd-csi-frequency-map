"""
Confirmation test of the repair on 6 fresh frequency-mapping failures, rule fixed before the run (see the docstring
of fdd_freqmap/confirm_repair.py). k = 5 and 40 reports x 3 draws, ARL only, switch. GPU ~80 min.
Output: results/week6_confirm_repair.json, results/VERDICT_confirm.txt.
  --verdict-only : recompute the verdict from the stored results (CPU, seconds)
  --tiny --device cpu : quick functional check
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.confirm_repair import main  # noqa: E402

if __name__ == "__main__":
    main()
