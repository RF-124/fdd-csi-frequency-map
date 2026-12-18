"""
Quick functional check: runs every experiment end to end on a handful of samples.

  python tools/smoke_test.py                 # all experiments (CPU: about 15-20 min; GPU: a few min)
  python tools/smoke_test.py --only 11,12    # just some of them
  python tools/smoke_test.py --device cpu

The numbers these runs print are meaningless (a few samples, one step); the check is only that each
script runs without errors. Results and checkpoints go to a scratch folder in the system temp
directory (FDD_RESULTS_DIR / FDD_CKPT_DIR), never to results/ or checkpoints/.
Experiment 01 (the authors' full test) has no small mode and is skipped.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# small settings for each experiment (by number)
SMALL = {
    "02": "--max-per-folder 8 --val-per-folder 4 --epochs 1 --folders 1",
    "03": "--samples 2 --scenarios 1",
    "04": "--adapt 2 --heldout 2 --steps 2 --eval-every 1 --batch 2 --scenarios 1",
    "05": "--step 250 --val-per-folder 2 --epochs 1 --folders 1",
    "06": "--samples 2 --scenarios 1",
    "07": "--tiny --scenarios 1 --steps 2 --batch 1 --eval-every 1",
    "08": "--tiny --only B-100-10 --steps 1 --batch 1 --eval-every 1",
    "09": "--tiny --only B-100-10 --ks 1 --steps 1 --eval-every 1",
    "10": "--tiny --only A-200-10 --ks 1 --draws 1 --steps 3",
    "11": "--tiny",
    "12": "--tiny --only A-200-10,A-30-10 --ks 1 --full-at 1 --draws 1 --steps 1",
    "13": "--tiny --only A-200-10,A-30-10 --k 1 --draws 1 --steps 1",
    "14": "--tiny --only C-200-10 --ks 5 --draws 1 --steps 1",
    "15": "--tiny --only A-200-10 --draws 1 --steps 1",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(SMALL), help="comma-separated experiment numbers, e.g. 02,11")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: what the scripts pick)")
    ap.add_argument("--scratch", default=str(Path(tempfile.gettempdir()) / "fdd_freqmap_smoke"))
    a = ap.parse_args()

    scratch = Path(a.scratch)
    (scratch / "results").mkdir(parents=True, exist_ok=True)
    (scratch / "checkpoints").mkdir(parents=True, exist_ok=True)
    for ck in (ROOT / "checkpoints").glob("*.pt"):           # so later experiments can run on their own
        if not (scratch / "checkpoints" / ck.name).exists():
            shutil.copy2(ck, scratch / "checkpoints" / ck.name)
    env = os.environ.copy()
    env["FDD_RESULTS_DIR"] = str(scratch / "results")
    env["FDD_CKPT_DIR"] = str(scratch / "checkpoints")
    env["PYTHONIOENCODING"] = "utf-8"

    summary = []
    for num in a.only.split(","):
        num = num.strip().zfill(2)
        script = next(iter(sorted((ROOT / "experiments").glob(f"{num}_*.py"))), None)
        if script is None or num not in SMALL:
            summary.append((num, "skipped", 0.0))
            continue
        cmd = [sys.executable, str(script)] + SMALL[num].split() + (["--device", a.device] if a.device else [])
        print(f"\n=== {script.name}  {SMALL[num]}", flush=True)
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        summary.append((script.name, "OK" if rc == 0 else f"FAILED (exit {rc})", time.time() - t0))

    print("\nSMOKE TEST SUMMARY (scratch folder: %s)" % scratch)
    for name, status, sec in summary:
        print(f"  {name:<36} {status:<18} {sec:6.0f} s")
    sys.exit(0 if all(s in ("OK", "skipped") for _, s, _ in summary) else 1)


if __name__ == "__main__":
    main()
