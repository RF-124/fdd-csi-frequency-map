"""
Spectral efficiency of the 5-report repair (additional evaluation, NOT pre-registered; see fdd_freqmap/spectral_efficiency.py).
Redoes the stored k = 5 adaptations of experiments 12 and 14 (14 scenarios, 3 draws) and reports the SE of the frozen
model, after 5 reports, and with perfect CSI. Stops if the re-run does not reproduce the stored NMSE.
Output: results/spectral_efficiency_k5.json. GPU ~1.5 h. --summary-only: the table from the stored results (CPU, seconds).
All command-line options of fdd_freqmap/spectral_efficiency.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.spectral_efficiency import main  # noqa: E402

if __name__ == "__main__":
    main()
