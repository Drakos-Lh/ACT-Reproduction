import sys
import runpy
from pathlib import Path

ROOT = Path.home() / "robot_learning"
ACT_DIR = ROOT / "act"

sys.path.insert(0, str(ACT_DIR))

import constants

DATASET_DIR = ROOT / "datasets/transfer_cube_baseline"

assert DATASET_DIR.is_dir()

assert all(
    (DATASET_DIR / f"episode_{i}.hdf5").is_file()
    for i in range(50)
)

constants.SIM_TASK_CONFIGS[
    "sim_transfer_cube_scripted"
]["dataset_dir"] = str(DATASET_DIR)

print("ACT repository:", ACT_DIR)
print("Dataset directory:", DATASET_DIR)
print("Dataset files: PASS")

runpy.run_path(
    str(ACT_DIR / "imitate_episodes.py"),
    run_name="__main__"
)
