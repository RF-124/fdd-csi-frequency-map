r"""
GPU RUNNER (optional helper) - runs queued experiment scripts on a local GPU, one after another.

Used during this project so that long GPU jobs could be queued and run unattended on a laptop.
HOW TO USE: open this file in VS Code and press the triangle (Run) button ONCE.
Leave the window open. Close it (or press Ctrl+C in the terminal) to stop.

WHAT IT DOES:
  Every 10 seconds it looks in the folder  gpu_queue\  (in the repository root) for job files.
  A job file is a text file whose first line names a script inside experiments\ or analysis\,
  for example:   experiments/12_fewshot_study.py

  Before starting any job it gives you a HEADS-UP:
    - it beeps and prints which script is about to run,
    - then waits 60 seconds. To cancel during those 60 seconds, delete
      the .job file in gpu_queue\ (or close this window).
  Then it runs the script with the Python that started the runner,
  keeps the laptop from sleeping while the job runs, and saves:
    - the full output to   gpu_queue\logs\<job>.log
    - a short status to    gpu_queue\done\<job>.json   (exit code, times)

SAFETY:
  It only runs .py files inside experiments\ or analysis\ of this repository.
  It never runs anything outside the folder, and never deletes your files.
"""
import ctypes
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
Q = REPO / "gpu_queue"
LOGS, DONE, RUNNING = Q / "logs", Q / "done", Q / "running"
HEARTBEAT = Q / "runner_heartbeat.txt"
COUNTDOWN = 60
SAFE_NAME = re.compile(r"^(experiments|analysis)/[\w\-]+\.py$")


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def keep_awake(on: bool):
    """Stop Windows sleeping while a job runs (no effect on other systems)."""
    try:
        flags = 0x80000000 | (0x00000001 if on else 0)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def beep():
    try:
        import winsound
        for _ in range(3):
            winsound.Beep(1000, 250)
            time.sleep(0.1)
    except Exception:
        print("\a", end="")


def run_job(job: Path):
    script = job.read_text(encoding="utf-8").strip().splitlines()[0].strip().replace("\\", "/")
    name = job.stem

    if not SAFE_NAME.match(script) or not (REPO / script).is_file():
        print(f"[{now()}] REJECTED {job.name}: '{script}' is not a .py file in the project folder.")
        DONE.joinpath(f"{name}.json").write_text(json.dumps(
            {"job": name, "script": script, "status": "rejected", "time": now()}, indent=2))
        job.unlink(missing_ok=True)
        return

    print("\n" + "=" * 70)
    print(f"[{now()}] HEADS-UP: about to run  {script}")
    print(f"  Starting in {COUNTDOWN} seconds. To CANCEL, delete gpu_queue\\{job.name}")
    print("=" * 70)
    beep()
    for left in range(COUNTDOWN, 0, -1):
        if not job.exists():
            print(f"[{now()}] Cancelled by you - skipping {script}.")
            DONE.joinpath(f"{name}.json").write_text(json.dumps(
                {"job": name, "script": script, "status": "cancelled", "time": now()}, indent=2))
            return
        if left % 10 == 0:
            print(f"  ...{left} s")
        time.sleep(1)

    running = RUNNING / job.name
    job.replace(running)
    log_path = LOGS / f"{name}.log"
    status = {"job": name, "script": script, "status": "running", "start": now()}
    DONE.joinpath(f"{name}.json").write_text(json.dumps(status, indent=2))

    print(f"[{now()}] RUNNING {script}  (log: gpu_queue\\logs\\{log_path.name})")
    keep_awake(True)
    t0 = time.time()
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, script], cwd=REPO,
                                    env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                print(line, end="")
                log.write(line)
                log.flush()
            proc.wait()
        code = proc.returncode
    except Exception as e:
        code = -1
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\nRUNNER ERROR: {type(e).__name__}: {e}\n")
    finally:
        keep_awake(False)

    minutes = (time.time() - t0) / 60
    status.update(status="finished" if code == 0 else "failed",
                  exit_code=code, end=now(), minutes=round(minutes, 1))
    DONE.joinpath(f"{name}.json").write_text(json.dumps(status, indent=2))
    running.unlink(missing_ok=True)
    print(f"[{now()}] {status['status'].upper()}: {script} (exit {code}, {minutes:.1f} min)")
    beep()


def main():
    for d in (Q, LOGS, DONE, RUNNING):
        d.mkdir(parents=True, exist_ok=True)

    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU FOUND"
    print(f"GPU runner started {now()}  |  Python: {sys.executable}  |  GPU: {gpu}")
    print("Waiting for jobs in gpu_queue/. Leave this window open. Ctrl+C to stop.\n")

    try:
        while True:
            HEARTBEAT.write_text(f"{now()} | {gpu}\n", encoding="utf-8")
            for job in sorted(Q.glob("*.job")):
                run_job(job)
            time.sleep(10)
    except KeyboardInterrupt:
        HEARTBEAT.write_text(f"{now()} | STOPPED\n", encoding="utf-8")
        print("\nRunner stopped.")


if __name__ == "__main__":
    main()
