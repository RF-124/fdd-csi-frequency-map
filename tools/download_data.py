"""
Download exactly the CSI-4CAST data this repository uses, into CSI-4CAST's own folder layout.

The reference is the CSI-4CAST authors' instructions (https://github.com/AI4OPT/CSI-4CAST). This is a
convenience script that reproduces what we downloaded for the paper:
  * FDD model weights               -> z_artifacts/weights/fdd/
  * normalisation statistics         -> z_artifacts/data/stats/{fdd,tdd}/normalization_stats.pkl
  * 27 training folders  (~50 GB)    -> z_artifacts/data/train/regular/<folder>/
  * 27 regular test folders          -> z_artifacts/data/test/regular/<folder>/
  * 17 generalization test folders   -> z_artifacts/data/test/generalization/<folder>/  (11 + 6 for experiment 14)
Each data folder holds H_U_hist.pt, H_U_pred.pt, H_D_pred.pt. Safe to re-run (finished folders are skipped).

Usage:  python tools/download_data.py [--dry-run] [--skip-train]
Needs:  pip install huggingface_hub  (and ~70 GB of free disk space with the training folders).
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdd_freqmap.paths import CSI4CAST_ROOT  # noqa: E402

ORG = "CSI-4CAST"
FILES = ["H_U_hist.pt", "H_U_pred.pt", "H_D_pred.pt"]
TRAIN = [f"cm_{cm}_ds_{ds}_ms_{ms}" for cm in "ACD" for ds in ("030", "100", "300") for ms in ("001", "010", "030")]
GEN = ["cm_A_ds_030_ms_010", "cm_A_ds_050_ms_010", "cm_A_ds_100_ms_010", "cm_A_ds_200_ms_010", "cm_A_ds_300_ms_010",
       "cm_A_ds_400_ms_010", "cm_A_ds_100_ms_003", "cm_A_ds_100_ms_030", "cm_A_ds_100_ms_045", "cm_B_ds_100_ms_010",
       "cm_E_ds_100_ms_010",
       # experiment 14 (confirmation test)
       "cm_C_ds_200_ms_010", "cm_C_ds_400_ms_010", "cm_A_ds_200_ms_001", "cm_A_ds_400_ms_001", "cm_A_ds_200_ms_030",
       "cm_A_ds_400_ms_030"]


def fetch_folder(snapshot_download, repo, target: Path, tmp: Path, dry):
    if all((target / f).is_file() for f in FILES):
        print(f"  have  {target.relative_to(CSI4CAST_ROOT)}")
        return
    print(f"  get   {ORG}/{repo} -> {target.relative_to(CSI4CAST_ROOT)}")
    if dry:
        return
    local = tmp / repo
    snapshot_download(repo_id=f"{ORG}/{repo}", repo_type="dataset", local_dir=str(local))
    target.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        hits = [p for p in local.rglob(f) if ".cache" not in p.parts]
        shutil.move(str(hits[0]), str(target / f))
    shutil.rmtree(local, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="only print what would be downloaded")
    ap.add_argument("--skip-train", action="store_true", help="skip the 27 training folders (~50 GB)")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    z = CSI4CAST_ROOT / "z_artifacts"
    tmp = CSI4CAST_ROOT / "_download_tmp"
    print("CSI-4CAST:", CSI4CAST_ROOT)
    print("weights (fdd) ->", z / "weights")
    if not a.dry_run:
        snapshot_download(repo_id=f"{ORG}/weights", allow_patterns=["fdd/*"], local_dir=str(z / "weights"))
    print("normalisation statistics ->", z / "data" / "stats")
    if not a.dry_run:
        local = tmp / "stats"
        snapshot_download(repo_id=f"{ORG}/stats", repo_type="dataset", local_dir=str(local))
        for scen in ("fdd", "tdd"):
            hits = [p for p in local.rglob("normalization_stats.pkl") if scen in [q.lower() for q in p.parts]]
            if hits:
                (z / "data" / "stats" / scen).mkdir(parents=True, exist_ok=True)
                shutil.copy(str(hits[0]), str(z / "data" / "stats" / scen / "normalization_stats.pkl"))
    if not a.skip_train:
        for f in TRAIN:
            fetch_folder(snapshot_download, f"train_regular_{f}", z / "data" / "train" / "regular" / f, tmp, a.dry_run)
    for f in TRAIN:
        fetch_folder(snapshot_download, f"test_regular_{f}", z / "data" / "test" / "regular" / f, tmp, a.dry_run)
    for f in GEN:
        fetch_folder(snapshot_download, f"test_generalization_{f}", z / "data" / "test" / "generalization" / f, tmp, a.dry_run)
    shutil.rmtree(tmp, ignore_errors=True)
    print("done" if not a.dry_run else "dry run only - nothing downloaded")


if __name__ == "__main__":
    main()
