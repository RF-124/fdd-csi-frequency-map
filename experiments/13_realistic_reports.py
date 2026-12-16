"""
Realistic DL reports (noisy, compressed) for the 5-report repair. Needs results/week4_fewshot_study.json.
Output: results/week5_realistic_reports.json, results/VERDICT_realistic.txt. GPU ~78 min.
All command-line options of fdd_freqmap/fewshot_realistic.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.fewshot_realistic import main  # noqa: E402

if __name__ == "__main__":
    main()
