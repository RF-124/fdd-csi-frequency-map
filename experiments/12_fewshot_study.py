"""
The big few-shot study: 8 scenarios x k = 1,2,5,10,20,40 DL reports x 3 draws, ARL (+ whole model at k=5), switch.
Crash-safe: re-run to resume. Output: results/week4_fewshot_study.json, results/VERDICT.txt. GPU ~5.2 h.
All command-line options of fdd_freqmap/fewshot_study.py can be added (e.g. --tiny --device cpu for a quick check).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.fewshot_study import main  # noqa: E402

if __name__ == "__main__":
    main()
