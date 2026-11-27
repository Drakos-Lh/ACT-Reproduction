# ACT Reproduction | ACT 工程复现

Reproduction of **Action Chunking with Transformers (ACT)** on the ALOHA simulated cube-transfer task, covering demonstration collection, data analysis, training, policy rollout and evaluation.

本项目基于 ACT 官方实现，完成从仿真专家示范采集到自主策略推理的完整工程闭环，为后续真实机器人模仿学习及视触觉融合研究提供基础。

**Status / 当前状态:** Engineering reproduction completed; functional and performance reproduction pending. 工程复现完成；完整方块交接功能及官方性能指标尚未复现。

## 1. Upstream / 官方实现

- Paper: [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705)
- Official repository: [tonyzhaozh/act](https://github.com/tonyzhaozh/act)
- Recorded upstream commit: `742c753c0d4a5d87076c8f69e5628c79a8cc5488` (see `environment/upstream.txt` for the actual local checkout at archival time).

The core ACT implementation belongs to the original authors. This repository archives the reproduction-specific scripts, observations and experiment results; it does not redistribute the upstream source. Follow the upstream repository's license and attribution requirements.

## 2. Pipeline / 实验链路

```text
MuJoCo simulation → Scripted expert policy → Joint-space replay
 → HDF5 demonstrations → Dataset / DataLoader → ACT training
 → Checkpoint + normalization statistics → Policy rollout → Evaluation
```

| Stage | Status |
| --- | --- |
| Paper and source-code study / 理论与源码学习 | Completed |
| Environment and GPU verification / 环境与 GPU 验证 | Completed |
| 1/5/50-episode demonstration collection / 分阶段采集 | Completed |
| Data diversity and DataLoader verification / 数据分析 | Completed |
| Forward/backward passes and optimizer updates / 网络验证 | Completed |
| Full training and checkpoint generation / 训练与保存 | Completed |
| Autonomous inference and 50-rollout evaluation / 自主推理及评价 | Completed |
| Temporal aggregation / 时序融合 | Qualitative verification (partial evaluation) |
| Successful cube transfer and official-level performance / 功能与性能复现 | Pending |

## 3. Environment and configuration / 实验配置

Ubuntu 22.04.5 LTS; NVIDIA RTX 3050 Laptop GPU (4 GiB), driver 550.163.01; Python 3.9.23, PyTorch 2.0.0+cu118, torchvision 0.15.1+cu118, NumPy 1.24.4. MuJoCo / dm_control and remaining dependencies are recorded from the local environment in `environment/` when available.

| Parameter | Value |
| --- | --- |
| Task | `sim_transfer_cube_scripted` |
| Demonstrations | 50 episodes × 400 steps |
| Train / validation split | 40 / 10 episodes |
| Observation | Top RGB camera (480 × 640), 14-D qpos |
| Action | 14-D joint/gripper targets |
| Control frequency | 50 Hz |
| Backbone | ResNet18 |
| Model parameters | 83,923,087 |
| Hidden dimension / FFN | 512 / 3200 |
| Encoder / decoder layers | 4 / 7 |
| Attention heads / latent dim | 8 / 32 |
| Action chunk size / KL weight | 100 / 10 |
| Optimizer / learning rate | AdamW / 1e-5 |
| Batch size / precision | 8 / FP32 |
| Training seed / epochs | 0 / 50 |

## 4. Results / 实验结果

### Data and training

- Five-episode diversity analysis: initial cube position varies while initial robot rotational joint states are consistent. Right-arm grasping trajectories vary with the scene; left-arm receiving trajectories are more consistent. Pixel centers are image-based estimates, not world coordinates.
- Official DataLoader validation passed: image `(1,1,3,480,640)`, qpos `(1,14)`, raw action `(1,400,14)`, chunk `(1,100,14)`; padding masks verified at multiple time steps.
- Model forward and backward verification passed, including finite gradients and actual parameter updates.
- Batch size 8, three-epoch capacity test: peak PyTorch allocated 3351.21 MiB, peak reserved 3686 MiB. The 50-epoch run completed in 166 s. The earlier batch-size-1, 20-epoch run is a separate pilot, not the 50-epoch run.

### Policy evaluation

| Metric | ACT-50, no temporal aggregation | ACT-50, temporal aggregation |
| --- | ---: | --- |
| Completed evaluation rollouts | 50 | Partial observation; final count not yet confirmed |
| Reward ≥ 1 | 6/50 (12%) | Not established |
| Reward ≥ 2 | 1/50 (2%) | Not established |
| Reward ≥ 3 | 0/50 | Not established |
| Reward ≥ 4 (success) | 0/50 | Not established |
| Average return | 0.16 | Not established |
| Evaluation wall time | 608.35 s | Not established |
| Motion quality | Visible jitter, rushed motion | Jitter visibly reduced; grasping remained too rapid/imprecise |

The reward thresholds are the official simulation criteria. Temporal aggregation was observed qualitatively on the same weights; no quantitative smoothness improvement or success-rate improvement is claimed. The original recommended 2000-epoch training budget was not run in this reproduction. Further training and performance validation are deferred to later research with adequate compute resources. The cause of the low success rate has not been isolated.

## 5. Repository layout / 仓库结构

```text
ACT-Reproduction/
├── README.md
├── .gitignore
├── analysis/       # Local reproduction scripts
├── environment/    # Local dependency and upstream version records
├── results/        # Diversity CSV/PNG, training curves, evaluation summaries
└── logs/           # Selected experiment logs
```

Only files found locally are archived. Large raw datasets, checkpoints, environments, and rollout videos are excluded by default. See `environment/archive_manifest.txt` for copied and missing files.

## 6. Reproduce locally / 复现方法

The archived analysis scripts use `~/robot_learning` as their working root. Create the original ACT checkout there, and copy the archived `analysis/*.py` to the sibling `analysis` directory. Use the upstream README and the recorded dependency versions to create the `act` Conda environment; install upstream DETR as described there. The commands below assume the environment is already set up. They were used during the original local experiment, not independently rerun during archival.

```bash
mkdir -p ~/robot_learning
cd ~/robot_learning
git clone https://github.com/tonyzhaozh/act.git act
cd act
git checkout 742c753c0d4a5d87076c8f69e5628c79a8cc5488
# Use the recorded upstream commit if environment/upstream.txt differs.
conda activate act
unset PYTHONPATH
export PYTHONNOUSERSITE=1
```

From the root of **this archive repository**, restore the helper scripts:

```bash
mkdir -p ~/robot_learning/{analysis,logs,datasets,checkpoints,evaluations}
cp analysis/*.py ~/robot_learning/analysis/
```

Collect demonstrations (do not overwrite existing datasets):

```bash
cd ~/robot_learning/act
for spec in smoke:1 small:5 baseline:50; do
    name=${spec%:*}; count=${spec#*:}
    dir="$HOME/robot_learning/datasets/transfer_cube_$name"
    if [ -d "$dir" ] && [ -n "$(ls -A "$dir")" ]; then
        echo "Skipping nonempty dataset: $dir"; continue
    fi
    mkdir -p "$dir"
    MUJOCO_GL=egl python -u record_sim_episodes.py \
        --task_name sim_transfer_cube_scripted --dataset_dir "$dir" \
        --num_episodes "$count" 2>&1 | tee "$HOME/robot_learning/logs/collection_$name.log"
done
```

Run independent verification scripts (in the `act` environment):

```bash
cd ~/robot_learning/act
python ~/robot_learning/analysis/analyze_demonstrations.py
python ~/robot_learning/analysis/inspect_act_dataloader.py
python ~/robot_learning/analysis/verify_act_model.py
python ~/robot_learning/analysis/verify_act_training.py
```

Train the 50-epoch model (use a new checkpoint directory if repeating):

```bash
cd ~/robot_learning/act
set -o pipefail
CKPT="$HOME/robot_learning/checkpoints/transfer_cube_b8_e50_seed0"
MUJOCO_GL=egl MPLBACKEND=Agg python -u ~/robot_learning/analysis/run_act_baseline.py \
    --task_name sim_transfer_cube_scripted --ckpt_dir "$CKPT" \
    --policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 \
    --batch_size 8 --dim_feedforward 3200 --num_epochs 50 --lr 1e-5 --seed 0 \
    2>&1 | tee ~/robot_learning/logs/transfer_cube_b8_e50_seed0.log
```

Evaluate without or with temporal aggregation (separate output directories; select `MODE` before running):

```bash
MODE=no_temporal_agg  # or temporal_agg
EVAL="$HOME/robot_learning/evaluations/transfer_cube_e50/$MODE"
mkdir -p "$EVAL"
ln -sfn "$CKPT/policy_best.ckpt" "$EVAL/policy_best.ckpt"
ln -sfn "$CKPT/dataset_stats.pkl" "$EVAL/dataset_stats.pkl"
EXTRA=()
if [ "$MODE" = temporal_agg ]; then EXTRA+=(--temporal_agg); fi
MUJOCO_GL=egl MPLBACKEND=Agg python -u ~/robot_learning/analysis/run_act_baseline.py \
    --task_name sim_transfer_cube_scripted --ckpt_dir "$EVAL" \
    --policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 \
    --batch_size 8 --dim_feedforward 3200 --num_epochs 50 --lr 1e-5 --seed 0 \
    --eval "${EXTRA[@]}" 2>&1 | tee "$HOME/robot_learning/logs/eval_e50_$MODE.log"
```

This is an engineering reproduction record, not a claim of reproducing the paper's quantitative performance. Data collection was not recorded with a fixed seed; regenerated demonstrations may differ. The original trainer does not save a full resumable optimizer/RNG checkpoint.

## 7. Next stage / 后续工作

Discuss the next research phase with the supervisor: real-robot demonstration collection, vision-based ACT baseline on the target robot, and possible visuotactile integration. These are prospective tasks rather than completed results.
