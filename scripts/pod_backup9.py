"""Copy Phase 9 results from the pod to the public Hugging Face dataset. Never prints the token."""
import sys, time
from pathlib import Path
from huggingface_hub import HfApi

once = "--once" in sys.argv
while True:
    for folder in ("results/v9", "results/v10", "data/w411"):
        if Path(folder).exists():
            try:
                HfApi().upload_folder(folder_path=folder, repo_id="AAJ007/ritzrl-sqd-benchmarks", repo_type="dataset",
                                      path_in_repo=f"runs/rtx5090-2026-12-24/{folder}", commit_message="phase 9 backup")
                print("ok", folder, time.strftime("%H:%M:%S"), flush=True)
            except Exception as ex:
                print("failed", folder, type(ex).__name__, flush=True)
    if once:
        break
    time.sleep(150)
