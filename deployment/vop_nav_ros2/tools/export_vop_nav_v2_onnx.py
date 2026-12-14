#!/usr/bin/env python3
"""Export BPX VOP-Nav V2 (Stage 2 VOP-Net V2 + Stage 3 VOP-Nav V2 Actor) to ONNX.

Verifies exact numerical parity between PyTorch checkpoints and ONNX Runtime
inference, and writes a JSON model manifest with SHA-256 hashes and contracts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class VOPNavActorWrapper(nn.Module):
    """Exports only the deterministic actor branch of VOPNavActorCritic."""

    def __init__(self, actor: nn.Module):
        super().__init__()
        self.actor = actor

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.actor(observation)


def export_models(
    vop_ckpt: Path,
    nav_ckpt: Path,
    out_dir: Path,
    repo_root: Path = DEFAULT_REPO_ROOT,
    opset: int = 17,
) -> dict:
    sys.path.insert(0, str(repo_root / "source"))
    from loco_rl.modules.vop_nav_actor_critic import OBS_DIM, VOPNavActorCritic
    from stage2.model import load_model

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and validate Stage 2 VOP-Net V2
    vop_model, vop_saved = load_model(vop_ckpt, device="cpu")
    vop_model.eval()
    vop_sha = sha256_file(vop_ckpt)

    # 2. Load and validate Stage 3 VOP-Nav V2 Actor
    nav_saved = torch.load(nav_ckpt, map_location="cpu", weights_only=False)
    vop_meta = nav_saved.get("vop_metadata", {})
    expected_vop_sha = vop_meta.get("sha256")
    if expected_vop_sha and expected_vop_sha != vop_sha:
        raise ValueError(
            f"VOP-Net SHA mismatch: nav checkpoint expects {expected_vop_sha}, "
            f"but got {vop_sha} from {vop_ckpt}"
        )

    ac = VOPNavActorCritic(num_actor_obs=OBS_DIM, num_critic_obs=OBS_DIM, num_actions=12)
    ac.load_state_dict(nav_saved["model_state_dict"])
    ac.eval()
    actor_wrapper = VOPNavActorWrapper(ac.actor).eval()

    # 3. Export VOP-Net V2 -> ONNX
    vop_onnx_path = out_dir / "vop_net_v2.onnx"
    dummy_history = torch.full((1, 5, 40), 3.0, dtype=torch.float32)
    torch.onnx.export(
        vop_model,
        (dummy_history,),
        str(vop_onnx_path),
        input_names=["lidar_history"],
        output_names=["vop_intervals"],
        opset_version=opset,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(vop_onnx_path)))

    # 4. Export VOP-Nav V2 Actor -> ONNX
    nav_onnx_path = out_dir / "vop_nav_v2_actor.onnx"
    dummy_obs = torch.zeros((1, OBS_DIM), dtype=torch.float32)
    dummy_obs[:, 46:254] = 3.0  # valid lidar + depth range
    torch.onnx.export(
        actor_wrapper,
        (dummy_obs,),
        str(nav_onnx_path),
        input_names=["observation"],
        output_names=["action"],
        opset_version=opset,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(nav_onnx_path)))

    # 5. Parity verification on randomized & edge inputs
    rng = np.random.default_rng(20261209)
    vop_sess = ort.InferenceSession(str(vop_onnx_path), providers=["CPUExecutionProvider"])
    nav_sess = ort.InferenceSession(str(nav_onnx_path), providers=["CPUExecutionProvider"])

    vop_max_err = 0.0
    for idx in range(8):
        if idx == 0:
            sample = np.full((1, 5, 40), 6.0, dtype=np.float32)
        elif idx == 1:
            sample = np.full((1, 5, 40), 0.12, dtype=np.float32)
        else:
            sample = rng.uniform(0.12, 6.0, size=(1, 5, 40)).astype(np.float32)
        with torch.no_grad():
            pt_out = vop_model(torch.from_numpy(sample)).numpy()
        ort_out = vop_sess.run(None, {"lidar_history": sample})[0]
        assert ort_out.shape == (1, 360, 2), f"unexpected vop shape {ort_out.shape}"
        vop_max_err = max(vop_max_err, float(np.max(np.abs(pt_out - ort_out))))

    nav_max_err = 0.0
    for idx in range(8):
        obs = rng.normal(0.0, 0.5, size=(1, OBS_DIM)).astype(np.float32)
        obs[:, 46:86] = rng.uniform(0.12, 6.0, size=(1, 40)).astype(np.float32)
        obs[:, 86:254] = rng.uniform(0.12, 6.0, size=(1, 168)).astype(np.float32)
        obs[:, 257:] = rng.uniform(0.0, 1.0, size=(1, 720)).astype(np.float32)
        with torch.no_grad():
            pt_act = actor_wrapper(torch.from_numpy(obs)).numpy()
        ort_act = nav_sess.run(None, {"observation": obs})[0]
        assert ort_act.shape == (1, 12), f"unexpected action shape {ort_act.shape}"
        nav_max_err = max(nav_max_err, float(np.max(np.abs(pt_act - ort_act))))

    if vop_max_err > 1e-4 or nav_max_err > 1e-4:
        raise RuntimeError(
            f"ONNX parity check failed: vop_max_err={vop_max_err:.3e}, nav_max_err={nav_max_err:.3e}"
        )

    manifest = {
        "schema_version": 1,
        "policy_name": "bpx_vop_nav_v2",
        "control_dt_s": 0.02,
        "obs_dim": OBS_DIM,
        "action_dim": 12,
        "action_scale": 0.25,
        "kp": 30.0,
        "kd": 1.0,
        "episode_length_s": 9.0,
        "joint_names": [
            "fl_hip_roll_joint", "fl_hip_pitch_joint", "fl_knee_joint",
            "fr_hip_roll_joint", "fr_hip_pitch_joint", "fr_knee_joint",
            "hl_hip_roll_joint", "hl_hip_pitch_joint", "hl_knee_joint",
            "hr_hip_roll_joint", "hr_hip_pitch_joint", "hr_knee_joint",
        ],
        "default_joint_pos": [
            -0.1, 0.8, -1.4,
             0.1, 0.8, -1.4,
            -0.1, 0.8, -1.4,
             0.1, 0.8, -1.4,
        ],
        "joint_limits_soft_95": {
            "lower": [-0.829, -0.746, -2.615] * 4,
            "upper": [ 0.829,  2.476, -0.526] * 4,
        },
        "vop_net": {
            "onnx_file": vop_onnx_path.name,
            "onnx_sha256": sha256_file(vop_onnx_path),
            "source_ckpt": vop_ckpt.name,
            "source_sha256": vop_sha,
            "epoch": int(vop_saved.get("epoch", -1)),
            "model_config": vop_saved["model_config"],
            "input_config": vop_saved["input_config"],
            "label_config": vop_saved["label_config"],
            "onnx_parity_max_abs_err": vop_max_err,
        },
        "actor": {
            "onnx_file": nav_onnx_path.name,
            "onnx_sha256": sha256_file(nav_onnx_path),
            "source_ckpt": nav_ckpt.name,
            "source_sha256": sha256_file(nav_ckpt),
            "iter": int(nav_saved.get("iter", -1)),
            "onnx_parity_max_abs_err": nav_max_err,
        },
    }
    manifest_path = out_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Export BPX VOP-Nav V2 checkpoints to ONNX.")
    parser.add_argument(
        "--vop-ckpt",
        type=Path,
        default=DEFAULT_REPO_ROOT / "exports/deploy_vop_nav_v2/checkpoints/vop_net_v2_best.pt",
    )
    parser.add_argument(
        "--nav-ckpt",
        type=Path,
        default=DEFAULT_REPO_ROOT / "exports/deploy_vop_nav_v2/checkpoints/vop_nav_v2_model_6000.pt",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_REPO_ROOT / "exports/deploy_vop_nav_v2/models",
    )
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    manifest = export_models(args.vop_ckpt, args.nav_ckpt, args.out_dir, opset=args.opset)
    print("Export succeeded:")
    print(f"  VOP-Net V2 max abs err: {manifest['vop_net']['onnx_parity_max_abs_err']:.3e}")
    print(f"  Actor V2   max abs err: {manifest['actor']['onnx_parity_max_abs_err']:.3e}")
    print(f"  Manifest: {args.out_dir / 'model_manifest.json'}")


if __name__ == "__main__":
    main()
