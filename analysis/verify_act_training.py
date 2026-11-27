import runpy
import time
import csv
from pathlib import Path

import torch

ROOT = Path.home() / "robot_learning"
OUT_DIR = ROOT / "analysis/act_training_smoke"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_STEPS = 10

# ==================================================
# 1. Reuse the verified ACT model and dataset
# ==================================================

context = runpy.run_path(
    str(ROOT / "analysis/verify_act_model.py")
)

policy = context["policy"]
optimizer = context["optimizer"]
train_loader = context["train_loader"]

policy.train()

torch.cuda.empty_cache()
torch.cuda.synchronize()

print("\n" + "=" * 65)
print("ACT Training Smoke Test")
print("=" * 65)

print("Training steps:", NUM_STEPS)
print("Batch size:", train_loader.batch_size)
print("Precision: FP32")

# Track the parameters of the action prediction head
tracked_param = policy.model.action_head.weight

history = []

# ==================================================
# 2. GPU memory monitoring
# ==================================================

def memory_report(stage):

    torch.cuda.synchronize()

    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    peak = torch.cuda.max_memory_allocated() / 1024**2

    print(
        f"  [{stage}] "
        f"Allocated: {allocated:.2f} MiB | "
        f"Reserved: {reserved:.2f} MiB | "
        f"Peak: {peak:.2f} MiB"
    )

    return allocated, reserved, peak


# ==================================================
# 3. Actual training
# ==================================================

data_iterator = iter(train_loader)
total_start = time.perf_counter()

for step in range(1, NUM_STEPS + 1):

    torch.cuda.reset_peak_memory_stats()

    step_start = time.perf_counter()

    image, qpos, action, is_pad = next(data_iterator)

    image = image.cuda()
    qpos = qpos.cuda()
    action = action.cuda()
    is_pad = is_pad.cuda()

    optimizer.zero_grad(set_to_none=True)

    print(f"\n========== Step {step}/{NUM_STEPS} ==========")

    # Save parameters before update
    before = tracked_param.detach().clone()

    # ----------------------------------------------
    # Forward propagation
    # ----------------------------------------------

    loss_dict = policy(
        qpos,
        image,
        action,
        is_pad
    )

    loss = loss_dict["loss"]

    assert torch.isfinite(loss).item()

    memory_report("Forward")

    # ----------------------------------------------
    # Backward propagation
    # ----------------------------------------------

    loss.backward()

    grad = tracked_param.grad

    assert grad is not None

    grads = [
        p.grad
        for p in policy.parameters()
        if p.grad is not None
    ]

    assert grads

    assert torch.stack([
        torch.isfinite(g).all()
        for g in grads
    ]).all().item()

    grad_norm = grad.norm().item()

    memory_report("Backward")

    # ----------------------------------------------
    # Optimizer update
    # ----------------------------------------------

    optimizer.step()

    parameter_change = (
        tracked_param.detach() - before
    ).abs().max().item()

    assert parameter_change > 0
    assert torch.isfinite(tracked_param).all().item()

    allocated, reserved, peak = memory_report(
        "Optimizer"
    )

    elapsed = time.perf_counter() - step_start

    l1 = loss_dict["l1"].item()
    kl = loss_dict["kl"].item()
    total_loss = loss.item()

    print(f"  L1 Loss: {l1:.6f}")
    print(f"  KL Loss: {kl:.6f}")
    print(f"  Total Loss: {total_loss:.6f}")
    print(f"  Gradient norm: {grad_norm:.6f}")
    print(f"  Parameter change: {parameter_change:.8e}")
    print(f"  Step time: {elapsed:.3f} s")
    print("  Training step: PASS")

    history.append({
        "step": step,
        "l1": l1,
        "kl": kl,
        "loss": total_loss,
        "gradient_norm": grad_norm,
        "parameter_change": parameter_change,
        "allocated_mib": allocated,
        "reserved_mib": reserved,
        "peak_mib": peak,
        "seconds": elapsed
    })

# ==================================================
# 4. Save experiment results
# ==================================================

total_time = time.perf_counter() - total_start

csv_path = OUT_DIR / "training_smoke_metrics.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(history[0].keys())
    )

    writer.writeheader()
    writer.writerows(history)

# ==================================================
# 5. Final summary
# ==================================================

print("\n" + "=" * 65)
print("ACT Training Smoke Test Summary")
print("=" * 65)

print("Completed steps:", len(history))

print(
    "Maximum peak allocated memory:",
    f"{max(r['peak_mib'] for r in history):.2f} MiB"
)

print(
    "Maximum reserved memory:",
    f"{max(r['reserved_mib'] for r in history):.2f} MiB"
)

print(
    "Average step time:",
    f"{sum(r['seconds'] for r in history) / len(history):.3f} s"
)

print(f"Total time: {total_time:.3f} s")

print("Forward propagation: PASS")
print("Loss computation: PASS")
print("Backward propagation: PASS")
print("Gradient verification: PASS")
print("Optimizer update: PASS")
print("ACT training smoke test: PASS")

print("Metrics saved to:", csv_path)
