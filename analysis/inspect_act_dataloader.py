import sys
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

ROOT = Path.home() / "robot_learning"

sys.path.insert(0, str(ROOT / "act"))

from utils import load_data, set_seed

DATASET_DIR = ROOT / "datasets/transfer_cube_baseline"

NUM_EPISODES = 50
BATCH_SIZE = 1
CHUNK_SIZE = 100
CAMERA_NAMES = ["top"]

set_seed(0)

# ==================================================
# 1. Load official ACT dataset
# ==================================================

train_loader, val_loader, norm_stats, is_sim = load_data(
    str(DATASET_DIR),
    NUM_EPISODES,
    CAMERA_NAMES,
    BATCH_SIZE,
    BATCH_SIZE
)

print("\n========== Dataset Information ==========")

print("Simulation dataset:", is_sim)
print("Training episodes:", len(train_loader.dataset))
print("Validation episodes:", len(val_loader.dataset))

print("Training episode IDs:",
      train_loader.dataset.episode_ids)

print("Validation episode IDs:",
      val_loader.dataset.episode_ids)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))

assert len(train_loader.dataset) == 40
assert len(val_loader.dataset) == 10

assert not set(train_loader.dataset.episode_ids).intersection(
    val_loader.dataset.episode_ids
)

# ==================================================
# 2. Inspect normalization statistics
# ==================================================

print("\n========== Normalization Statistics ==========")

for key in ["qpos_mean", "qpos_std",
            "action_mean", "action_std"]:

    value = norm_stats[key]

    print(f"\n{key}:")
    print("Shape:", value.shape)
    print(np.round(value, 4))

    assert value.shape == (14,)
    assert np.isfinite(value).all()

# ==================================================
# 3. Inspect one training batch
# ==================================================

image, qpos, action, is_pad = next(iter(train_loader))

print("\n========== Training Batch ==========")

for name, data in [
    ("Image", image),
    ("Qpos", qpos),
    ("Action", action),
    ("Padding mask", is_pad)
]:
    print(f"{name}:")
    print("  Shape:", tuple(data.shape))
    print("  Dtype:", data.dtype)
    print("  Device:", data.device)

assert image.shape == (1, 1, 3, 480, 640)
assert qpos.shape == (1, 14)
assert action.shape == (1, 400, 14)
assert is_pad.shape == (1, 400)

assert torch.isfinite(image).all()
assert torch.isfinite(qpos).all()
assert torch.isfinite(action).all()

print("\nImage pixel range:",
      image.min().item(),
      image.max().item())

# ==================================================
# 4. Reproduce action chunk slicing
# ==================================================

action_chunk = action[:, :CHUNK_SIZE]
chunk_mask = is_pad[:, :CHUNK_SIZE]

print("\n========== Action Chunk ==========")

print("Chunk shape:", tuple(action_chunk.shape))
print("Mask shape:", tuple(chunk_mask.shape))

print("Valid actions:",
      (~chunk_mask).sum().item())

print("Padded actions:",
      chunk_mask.sum().item())

# ==================================================
# 5. Controlled sampling experiment
# ==================================================

print("\n========== Controlled Sampling ==========")

dataset = train_loader.dataset

for start_ts in [50, 150, 350]:

    # Temporarily fix the randomly sampled timestep.
    # No changes to ACT source code.

    with patch("utils.np.random.choice",
               return_value=start_ts):

        img, q, a, mask = dataset[0]

    chunk = a[:CHUNK_SIZE]
    chunk_mask = mask[:CHUNK_SIZE]

    valid = (~chunk_mask).sum().item()
    padded = chunk_mask.sum().item()

    expected_valid = min(CHUNK_SIZE, 400 - start_ts)

    print(f"\nStart timestep: {start_ts}")
    print("  Image shape:", tuple(img.shape))
    print("  Qpos shape:", tuple(q.shape))
    print("  Action chunk:", tuple(chunk.shape))
    print("  Valid actions:", valid)
    print("  Padded actions:", padded)

    assert valid == expected_valid
    assert padded == CHUNK_SIZE - expected_valid

print("\n========== Verification ==========")

print("Episode split: PASS")
print("Normalization statistics: PASS")
print("Dataset sampling: PASS")
print("DataLoader batch: PASS")
print("Action chunk slicing: PASS")
print("Padding mask: PASS")
print("ACT DataLoader verification: PASS")
