import csv
from pathlib import Path
from itertools import combinations

import h5py
import numpy as np
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path.home() / "robot_learning"
DATA_DIR = ROOT / "datasets/transfer_cube_small"
OUT_DIR = ROOT / "analysis/transfer_cube_small"

OUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_EPISODES = 5
DT = 0.02

# Rotational joints, excluding the two grippers
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER = [6, 13]

JOINT_NAMES = [
    "L_waist", "L_shoulder", "L_elbow",
    "L_forearm", "L_wrist_angle", "L_wrist_rotate",
    "L_gripper",
    "R_waist", "R_shoulder", "R_elbow",
    "R_forearm", "R_wrist_angle", "R_wrist_rotate",
    "R_gripper"
]

# ==================================================
# 2. Utility functions
# ==================================================

def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


def detect_cube(image):
    """Estimate red cube center in RGB image coordinates."""

    rgb = image.astype(np.int16)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    mask = (
        (r > 80) &
        (r > 1.5 * g) &
        (r > 1.5 * b) &
        (r - g > 40) &
        (r - b > 40)
    ).astype(np.uint8)

    n, labels, stats, centers = \
        cv2.connectedComponentsWithStats(mask)

    if n <= 1:
        return np.nan, np.nan, 0

    # Largest red connected component
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    area = stats[idx, cv2.CC_STAT_AREA]

    if area < 20:
        return np.nan, np.nan, area

    u, v = centers[idx]

    return float(u), float(v), int(area)


# ==================================================
# 3. Load and verify demonstration data
# ==================================================

qpos_all = []
action_all = []
initial_images = []
cube_centers = []
summary = []

print("=" * 65)
print("ACT Demonstration Diversity Analysis")
print("=" * 65)

for i in range(NUM_EPISODES):

    path = DATA_DIR / f"episode_{i}.hdf5"

    with h5py.File(path, "r") as f:

        qpos = f["observations/qpos"][:]
        qvel = f["observations/qvel"][:]
        action = f["action"][:]

        images = f["observations/images/top"]
        first_image = images[0]

        assert qpos.shape == (400, 14)
        assert qvel.shape == (400, 14)
        assert action.shape == (400, 14)
        assert images.shape == (400, 480, 640, 3)

        assert np.isfinite(qpos).all()
        assert np.isfinite(qvel).all()
        assert np.isfinite(action).all()

    u, v, area = detect_cube(first_image)

    tracking_rmse = np.rad2deg(
        rmse(qpos[:, ARM], action[:, ARM])
    )

    gripper_rmse = rmse(
        qpos[:, GRIPPER], action[:, GRIPPER]
    )

    qpos_all.append(qpos)
    action_all.append(action)
    initial_images.append(first_image)
    cube_centers.append([u, v])

    summary.append([
        i, len(qpos), u, v, area,
        tracking_rmse, gripper_rmse
    ])

    print(f"\nEpisode {i}:")
    print(f"  Timesteps: {len(qpos)}")
    print(f"  Cube center: ({u:.2f}, {v:.2f}) pixels")
    print(f"  Red component area: {area} pixels")
    print(f"  Arm tracking RMSE: {tracking_rmse:.4f} deg")
    print(f"  Gripper tracking RMSE: {gripper_rmse:.6f}")
    print("  Data integrity: PASS")

Q = np.stack(qpos_all)
A = np.stack(action_all)
P = np.array(cube_centers)

# ==================================================
# 4. Pairwise trajectory comparison
# ==================================================

print("\n" + "=" * 65)
print("Pairwise Comparison")
print("=" * 65)

pairwise = []

for i, j in combinations(range(NUM_EPISODES), 2):

    initial_difference = np.rad2deg(
        rmse(Q[i, 0, ARM], Q[j, 0, ARM])
    )

    pixel_distance = np.linalg.norm(P[i] - P[j])

    qpos_difference = np.rad2deg(
        rmse(Q[i][:, ARM], Q[j][:, ARM])
    )

    action_difference = np.rad2deg(
        rmse(A[i][:, ARM], A[j][:, ARM])
    )

    gripper_difference = rmse(
        A[i][:, GRIPPER], A[j][:, GRIPPER]
    )

    pairwise.append([
        i, j, initial_difference, pixel_distance,
        qpos_difference, action_difference,
        gripper_difference
    ])

    print(
        f"E{i} vs E{j} | "
        f"Initial q: {initial_difference:.4f} deg | "
        f"Cube: {pixel_distance:.2f} px | "
        f"Qpos: {qpos_difference:.4f} deg | "
        f"Action: {action_difference:.4f} deg | "
        f"Gripper: {gripper_difference:.6f}"
    )

# ==================================================
# 5. Initial scene visualization
# ==================================================

fig, axes = plt.subplots(1, NUM_EPISODES, figsize=(20, 4))

for i, ax in enumerate(axes):

    ax.imshow(initial_images[i])

    u, v = P[i]

    if np.isfinite([u, v]).all():
        ax.scatter(u, v, marker="+", s=150, color="yellow")
        ax.set_title(f"E{i}: ({u:.1f}, {v:.1f})")
    else:
        ax.set_title(f"E{i}: Detection failed")

    ax.axis("off")

fig.suptitle("Initial Observation Comparison")
fig.tight_layout()
fig.savefig(OUT_DIR / "initial_observations.png", dpi=180)
plt.close(fig)

# ==================================================
# 6. Joint trajectory and action comparison
# ==================================================

# Automatically select the most variable rotational
# joint of each arm across the five episodes.

joint_spread = np.std(Q, axis=0).mean(axis=0)

left = int(np.argmax(joint_spread[:6]))
right = 7 + int(np.argmax(joint_spread[7:13]))

time = np.arange(Q.shape[1]) * DT

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

for i in range(NUM_EPISODES):

    label = f"Episode {i}"

    axes[0, 0].plot(
        time, np.rad2deg(Q[i, :, left]), label=label
    )

    axes[0, 1].plot(
        time, np.rad2deg(Q[i, :, right]), label=label
    )

    axes[1, 0].plot(
        time, np.rad2deg(A[i, :, left]), label=label
    )

    axes[1, 1].plot(
        time, np.rad2deg(A[i, :, right]), label=label
    )

titles = [
    f"Qpos: {JOINT_NAMES[left]}",
    f"Qpos: {JOINT_NAMES[right]}",
    f"Action: {JOINT_NAMES[left]}",
    f"Action: {JOINT_NAMES[right]}"
]

for ax, title in zip(axes.flat, titles):
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Joint angle (deg)")
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()
fig.savefig(OUT_DIR / "trajectory_comparison.png", dpi=180)
plt.close(fig)

# ==================================================
# 7. Save numerical results
# ==================================================

with open(OUT_DIR / "episode_summary.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "episode", "timesteps",
        "cube_u_px", "cube_v_px", "red_area_px",
        "arm_tracking_rmse_deg",
        "gripper_tracking_rmse"
    ])

    writer.writerows(summary)


with open(OUT_DIR / "pairwise_comparison.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "episode_i", "episode_j",
        "initial_qpos_rmse_deg",
        "cube_distance_px",
        "qpos_rmse_deg",
        "action_rmse_deg",
        "gripper_action_rmse"
    ])

    writer.writerows(pairwise)

print("\n" + "=" * 65)
print("Final Dataset Summary")
print("=" * 65)

print("Episodes:", NUM_EPISODES)
print("Qpos array shape:", Q.shape)
print("Action array shape:", A.shape)
print("Total timesteps:", Q.shape[0] * Q.shape[1])
print("Selected left joint:", JOINT_NAMES[left])
print("Selected right joint:", JOINT_NAMES[right])

print("\nResults saved to:", OUT_DIR)
print("Analysis completed.")
