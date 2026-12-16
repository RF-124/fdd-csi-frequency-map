"""
Check that everything is in place before running experiments (no GPU work, changes nothing).
Prints: Python, PyTorch, CUDA/GPU, where CSI-4CAST was found, and whether its data, weights and
normalisation statistics are present.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from fdd_freqmap.paths import CKPT_DIR, CSI4CAST_ROOT, RESULTS_DIR  # noqa: E402


def check(label, path):
    ok = path.exists()
    print(f"  [{'ok' if ok else 'MISSING'}] {label}: {path}")
    return ok


def main():
    print("Python   :", sys.executable)
    print("PyTorch  :", torch.__version__, "| CUDA:", torch.version.cuda)
    print("GPU      :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)")
    print("CSI-4CAST:", CSI4CAST_ROOT)
    d = CSI4CAST_ROOT / "z_artifacts"
    oks = [check("FDD weights", d / "weights" / "fdd"),
           check("normalisation stats (FDD)", d / "data" / "stats" / "fdd" / "normalization_stats.pkl"),
           check("training data (27 folders)", d / "data" / "train" / "regular"),
           check("regular test data", d / "data" / "test" / "regular"),
           check("generalization test data", d / "data" / "test" / "generalization"),
           check("published results (for the analysis)", d / "outputs" / "testing" / "prediction_performance"),
           check("UL head checkpoint (27 conditions)", CKPT_DIR / "ul_head_all27.pt")]
    gen = d / "data" / "test" / "generalization"
    if gen.exists():
        print("  generalization folders present:", len([p for p in gen.iterdir() if p.is_dir()]))
    print("Results go to:", RESULTS_DIR)
    print("\nALL GOOD" if all(oks) else "\nSome items are missing - see README.md, section 'Setup'.")


if __name__ == "__main__":
    main()
