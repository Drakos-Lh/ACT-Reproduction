import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path.home() / "robot_learning"
sys.path.insert(0, str(ROOT / "act"))

from utils import load_data, set_seed
from policy import ACTPolicy

# ==================================================
# 1. Experiment configuration
# ==================================================

DATASET_DIR = ROOT / "datasets/transfer_cube_baseline"

BATCH_SIZE = 1
CHUNK_SIZE = 100

set_seed(0)

policy_config = {
    "lr": 1e-5,
    "lr_backbone": 1e-5,
    "backbone": "resnet18",
    "num_queries": CHUNK_SIZE,
    "kl_weight": 10,
    "hidden_dim": 512,
    "dim_feedforward": 3200,
    "enc_layers": 4,
    "dec_layers": 7,
    "nheads": 8,
    "camera_names": ["top"],
}

assert torch.cuda.is_available()

device = torch.device("cuda")

print("=" * 60)
print("ACT Model Verification")
print("=" * 60)

print("GPU:", torch.cuda.get_device_name(0))

# ==================================================
# 2. Load dataset
# ==================================================

print("\n[1/5] Loading demonstration dataset...")

train_loader, val_loader, stats, _ = load_data(
    str(DATASET_DIR),
    50,
    ["top"],
    BATCH_SIZE,
    BATCH_SIZE
)

image, qpos, action, is_pad = next(iter(train_loader))

image = image.to(device)
qpos = qpos.to(device)
action = action.to(device)
is_pad = is_pad.to(device)

print("Image:", tuple(image.shape))
print("Qpos:", tuple(qpos.shape))
print("Action:", tuple(action.shape))
print("Padding mask:", tuple(is_pad.shape))

# ==================================================
# 3. Build original ACT model
# ==================================================

print("\n[2/5] Building original ACT model...")

torch.cuda.reset_peak_memory_stats()

# The original ACT model builder parses command-line
# arguments internally. Supply required arguments
# temporarily without modifying the official source.

model_args = [
    "verify_act_model.py",
    "--ckpt_dir", str(ROOT / "checkpoints/model_test"),
    "--policy_class", "ACT",
    "--task_name", "sim_transfer_cube_scripted",
    "--seed", "0",
    "--num_epochs", "1",
]

with patch.object(sys, "argv", model_args):
    policy = ACTPolicy(policy_config)

policy = policy.to(device)

total_params = sum(
    p.numel() for p in policy.parameters()
)

trainable_params = sum(
    p.numel()
    for p in policy.parameters()
    if p.requires_grad
)

print("Total parameters:", f"{total_params:,}")
print("Trainable parameters:", f"{trainable_params:,}")
print("Parameter count (M):", total_params / 1e6)

print("CVAE latent dimension:", policy.model.latent_dim)
print("Action queries:", policy.model.num_queries)

optimizer = policy.configure_optimizers()
print("Optimizer:", type(optimizer).__name__)

# ==================================================
# 4. Forward pass with expert actions
# ==================================================

print("\n[3/5] Testing supervised forward pass...")

policy.eval()

with torch.no_grad():

    loss_dict = policy(
        qpos,
        image,
        action,
        is_pad
    )

for name, value in loss_dict.items():

    print(f"{name}: {value.item():.6f}")
    assert torch.isfinite(value).all()

expected_loss = (
    loss_dict["l1"]
    + policy_config["kl_weight"] * loss_dict["kl"]
)

assert torch.allclose(
    loss_dict["loss"],
    expected_loss
)

print("L1 loss: PASS")
print("KL loss: PASS")
print("Combined loss: PASS")

# ==================================================
# 5. Forward pass without expert actions
# ==================================================

print("\n[4/5] Testing inference forward pass...")

with torch.inference_mode():

    predicted_action = policy(
        qpos,
        image
    )

print("Predicted action shape:",
      tuple(predicted_action.shape))

print("Predicted action range:",
      predicted_action.min().item(),
      predicted_action.max().item())

assert predicted_action.shape == (
    BATCH_SIZE,
    CHUNK_SIZE,
    14
)

assert torch.isfinite(predicted_action).all()

print("Action chunk prediction: PASS")

# ==================================================
# 6. GPU memory report
# ==================================================

print("\n[5/5] GPU memory report...")

torch.cuda.synchronize()

allocated = torch.cuda.memory_allocated() / 1024**2
reserved = torch.cuda.memory_reserved() / 1024**2
peak = torch.cuda.max_memory_allocated() / 1024**2

print(f"Allocated memory: {allocated:.2f} MiB")
print(f"Reserved memory: {reserved:.2f} MiB")
print(f"Peak allocated memory: {peak:.2f} MiB")

print("\n" + "=" * 60)

print("ACT model construction: PASS")
print("Supervised forward pass: PASS")
print("Loss computation: PASS")
print("Inference forward pass: PASS")
print("ACT model verification: PASS")

print("=" * 60)
