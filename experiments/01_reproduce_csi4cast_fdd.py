"""
Reproduce the authors' published FDD result (their test "job 139": CSI-4CAST, FDD, regular track,
27 conditions x 6 SNRs = 162 scenarios), running THEIR testing program unchanged.

Two small additions, both without editing their code:
  * fdd_freqmap.safe_load allowlists the 7 settings classes stored in their checkpoints (PyTorch >= 2.6);
  * gradients are switched off (the original test keeps them on and runs out of memory on a 4 GB GPU).
Writes a new timestamped result folder under CSI-4CAST/z_artifacts/outputs/testing/ (the authors'
original results are kept). Compare with analysis/compare_reproduction.py. GPU ~60 min.
"""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.paths import CSI4CAST_ROOT, PROJECT_ROOT  # noqa: E402


def main():
    env = os.environ.copy()
    env["SLURM_ARRAY_TASK_ID"] = "139"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(CSI4CAST_ROOT), env.get("PYTHONPATH", "")])
    code = ("import fdd_freqmap.safe_load, runpy, torch; torch.set_grad_enabled(False); "
            "runpy.run_module('src.testing.prediction_performance.main', run_name='__main__')")
    print("Running the authors' test (job 139) in", CSI4CAST_ROOT, flush=True)
    proc = subprocess.run([sys.executable, "-c", code], cwd=CSI4CAST_ROOT, env=env)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
