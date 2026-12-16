"""Where things live.

PROJECT_ROOT  : this repository.
CSI4CAST_ROOT : the authors' CSI-4CAST repository (code, data, weights). Found automatically:
                1. the environment variable CSI4CAST_ROOT, if set;
                2. a folder named CSI-4CAST next to this repository (or one level higher);
                3. any parent folder of this repository that is a CSI-4CAST checkout
                   (so this repository can also sit inside the CSI-4CAST folder).
CKPT_DIR      : trained UL heads (small, included in the repository).
RESULTS_DIR   : every experiment writes its JSON/CSV/TXT result here.

For quick functional checks (--tiny) set FDD_RESULTS_DIR and FDD_CKPT_DIR to a scratch folder,
so the real result files and checkpoints are not overwritten.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _is_csi4cast(p: Path) -> bool:
    return (p / "src" / "cp" / "models").is_dir() and (p / "src" / "utils" / "data_utils.py").is_file()


def find_csi4cast_root() -> Path:
    candidates = []
    if os.environ.get("CSI4CAST_ROOT"):
        candidates.append(Path(os.environ["CSI4CAST_ROOT"]))
    candidates += [PROJECT_ROOT.parent / "CSI-4CAST", PROJECT_ROOT.parent.parent / "CSI-4CAST"]
    candidates += list(PROJECT_ROOT.parents)
    for c in candidates:
        if _is_csi4cast(c):
            return c.resolve()
    raise FileNotFoundError(
        "Could not find the CSI-4CAST repository. Clone https://github.com/AI4OPT/CSI-4CAST next to this "
        "folder (as 'CSI-4CAST'), or set the environment variable CSI4CAST_ROOT to its path. See README.md.")


CSI4CAST_ROOT = find_csi4cast_root()
CKPT_DIR = Path(os.environ.get("FDD_CKPT_DIR") or PROJECT_ROOT / "checkpoints")
RESULTS_DIR = Path(os.environ.get("FDD_RESULTS_DIR") or PROJECT_ROOT / "results")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
