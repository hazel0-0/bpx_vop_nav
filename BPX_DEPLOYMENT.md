# BPX VOP-Nav Deployment

The project runs in a dedicated `uv` environment on the GPU server. It pins Python 3.11, Isaac Sim `5.1.0`, and Isaac Lab commit `e0fe79ddbb9f0b5dfae0981e70f99a5e7a40cd79`. The Isaac Lab source is copied from the matching local checkout because the remote Pod does not have working GitHub access. The BPX USD/URDF lives under `BPX/`. Navigation now outputs 12 joint actions directly; the historical C2 asset is retained but is not loaded by training or playback.

## Server Paths

- Project source, BPX assets, datasets, logs, checkpoints, and evaluation output: `/home/haz/projects/bpx-vop-nav` on the persistent home mount.
- uv executable remains with the source under `/home/haz/projects/bpx-vop-nav/.tools`; the managed Python, uv environment/cache, and Isaac Lab checkout are under `/scratch/user-runtime/haz/bpx-vop-nav` so uv can link cached packages on the same filesystem.
- Temporary prefetched wheels can be staged under the project-specific `/dev/shm/bpx-vop-nav/wheelhouse`; the installer uses them with the locked requirements and keeps the environment/cache on scratch.

The Python environment and caches can be recreated. Datasets and training outputs are kept on the persistent project path. No other project environment, cache, dataset, Docker daemon, or container is used.

## Setup

The local machine needs `uv`, `rsync`, the SSH alias `haz`, and a local Isaac Lab checkout at the pinned commit. From this repository:

```bash
./scripts/ops/haz.sh sync
./scripts/ops/haz.sh install
./scripts/ops/haz.sh verify
./scripts/ops/haz.sh smoke
```

`sync` checks the local Isaac Lab commit, synchronizes project code and assets without deleting remote files, transfers the uv executable, and copies the pinned Isaac Lab source. It verifies the BPX USD asset and initializes project markers in the selected directories. `install` creates the project-specific Python 3.11 environment, installs Isaac Sim and Isaac Lab dependencies, then installs the BPX project packages. `verify` checks imports, CUDA, and visible GPUs. `smoke` launches a two-environment headless Isaac simulation and checks upstream task/PPO configuration, 254-dimensional BasicNav observations, 12 direct joint actions, action scaling, sensor dimensions, and original endpoint/deadline sampling.

The current `ssh haz` target is a Kubernetes Pod with 8 RTX 5090 GPUs and Python 3.10, but no uv or PyTorch. The setup installs its own uv and Python in project-owned paths. `/scratch` is volatile; a Pod restart can discard it, so rerun `sync` and `install` after restart. Project data and checkpoints remain under `/home/haz/projects/bpx-vop-nav`.

## Training Sequence

Task launchers write persistent run directories and detach from SSH. `status`, `log`, and `stop` manage them after reconnecting.

```bash
# Small BasicNav smoke training, followed by full BasicNav.
./scripts/ops/haz.sh train --task BPX-VOP-BasicNav --num_envs 16 --max_iterations 2 --name smoke
./scripts/ops/haz.sh status
./scripts/ops/haz.sh train --task BPX-VOP-BasicNav --num_envs 4096 --max_iterations 6000

# Collect and prepare BPX trajectories, then train VOP-Net.
./scripts/ops/haz.sh collect --checkpoint /home/haz/projects/bpx-vop-nav/logs/navigation/<basic-run>/model_6000.pt
./scripts/ops/haz.sh train-vop --dataset /home/haz/projects/bpx-vop-nav/data/datasets/<collection-run>/prepared --epochs 50

# Train and evaluate full BPX VOP-Nav.
./scripts/ops/haz.sh train --task BPX-VOP-Nav --vop_checkpoint /home/haz/projects/bpx-vop-nav/logs/stage2/training/<vop-run>/best.pt --num_envs 4096 --max_iterations 6000
./scripts/ops/haz.sh evaluate --task BPX-VOP-Nav --checkpoint /home/haz/projects/bpx-vop-nav/logs/navigation/<vop-nav-run>/model_6000.pt --vop_checkpoint /home/haz/projects/bpx-vop-nav/logs/stage2/training/<vop-run>/best.pt
```

For recovery, use `resume CHECKPOINT` and keep its `config.json` and curriculum state in the same run directory. Use `play` with matching navigation and VOP checkpoints. Export persistent outputs to a new local directory:

```bash
./scripts/ops/haz.sh export artifacts ./exports/bpx-vop-nav-runs
./scripts/ops/haz.sh export datasets ./exports/bpx-vop-nav-datasets
```

## Upstream BasicNav behavior

The baseline is `braveDY/vop_nav@4b6e4e5b0ca3eb399f66ffb15c98b4f174f99b41`.
BasicNav and VOP-Nav actor/critic implementations, reward functions, and navigation
curriculum are restored to that commit. BPX uses the original PPO configuration:
learning rate `1e-3`, adaptive schedule, entropy coefficient `0.003`, 48 rollout
steps per environment, 5 epochs, 4 mini-batches, 6000 iterations. Default parallel
environment count is 4096.

The original task samples starts in the negative-x end zone and goals in the
positive-x end zone, typically about 9–10 m apart, with random 7–9 s deadlines.
It uses the original heading randomization and distance-based terrain curriculum.
There is no progressive short-distance sampler or added distance-progress reward.
Success still requires being within 0.5 m at the deadline without a failure.

## Monitoring and playback

`--visualize` enables passive blue spawn/green goal markers and a live HUD, plus
an environment-0 `episodes.jsonl`. It does not change rewards, commands, curriculum,
reset state, or random sampling. `play --scenario Training` uses original endpoint
sampling as well. Named evaluation scenarios retain the upstream protocol.
TensorBoard remains the upstream training logger and can be forwarded over SSH.

```bash
./scripts/ops/haz.sh train --task BPX-VOP-BasicNav --num_envs 4096 --device cuda:0 --seed 1 --max_iterations 6000 --visualize --name basicnav-joint-upstream
```

The existing navigation TensorBoard service uses port 16087:

```bash
ssh -N -L 16087:127.0.0.1:16087 haz
```

## BPX Control Contract

- The navigation actor outputs 12 joint position offsets in FL, FR, HL, HR order,
  with hip-roll, hip-pitch, knee for each leg.
- Targets are `default_joint_pos + 0.25 * action`, using Isaac Lab's native
  `JointPositionAction`, exactly as the upstream control structure does.
- There is no velocity-command limit, C2 inference, low-level history, or custom
  action-delay bridge. BPX geometry, default posture, PD gains and physical joint
  limits remain specific to the robot.
- Observations retain the original 254 dimensions: 46 state/action values, 40
  horizontal LiDAR distances, and 12×14 optical-axis depth values. The previous
  12 actions come from the navigation action manager. Contact forces are not policy inputs.
- BPX sensor extrinsics and horizontal ray compensation are retained. The
  pinned Isaac Lab implementation needs `horizontal_res=8.9` to emit 40 physical
  rays with 9-degree spacing. The IMU state is simulated torso state; this is not
  a real sensor driver.
- Collection writes the direct 12 joint actions with `action_joint_names` and
  `action_scale=0.25`; it does not label them as velocity commands. Existing
  velocity-action datasets remain readable for historical analysis.

Historical 3-action PPO checkpoints are incompatible with the restored 12-action
networks. Start a new run; preserve old logs and checkpoints in their original
run directories. Server source backups are stored under `.ops/backups/` before
this migration. The original Go2 task's policy now accepts 12 actions again;
its sensor geometry has not been adapted to the pinned Isaac Lab ray-count quirk.
