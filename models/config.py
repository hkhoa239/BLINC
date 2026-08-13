"""Hyperparameters for the agent encoder–decoder world model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

# All curated BLINC folders. Twin ``_noint`` episodes are dropped in the loader.
ALL_FOLDERS: Tuple[str, ...] = (
    "headon",
    "crossing",
    "overtaking",
    "converging",
    "headon_hh",
    "crossing_hh",
    "overtaking_hh",
    "converging_hh",
    "headon_hh_react",
    "crossing_hh_react",
    "overtaking_hh_react",
    "converging_hh_react",
    "headon_rand_hh_react",
    "crossing_rand_hh_react",
    "overtaking_rand_hh_react",
    "converging_rand_hh_react",
)

# Agent observation at each history step (kinematics only; no forces / GT factors).
# [x, y, vx, vy, rel_x, rel_y, rel_vx, rel_vy, dist, speed, dvel, sin(yaw), cos(yaw)]
OBS_DIM = 13

# Next-step fields from ``*_targets.npz`` predicted by the aux head (not the traj decoder).
AUX_SCALAR: Tuple[str, ...] = ("v0", "dvel", "agility", "noise")
AUX_VEC2: Tuple[str, ...] = ("robot_force", "social_force")
AUX_KEYS: Tuple[str, ...] = AUX_SCALAR + AUX_VEC2


@dataclass
class WorldModelConfig:
    data_root: Path = REPO_ROOT / "data"
    output_root: Path = REPO_ROOT / "outputs"
    train_name: str = "agent_wm"
    output_dir: Path = REPO_ROOT / "outputs" / "agent_wm"
    ckpt_dir: Path = REPO_ROOT / "outputs" / "agent_wm"

    folders: List[str] = field(default_factory=lambda: list(ALL_FOLDERS))
    exclude_noint: bool = True
    test_fraction: float = 0.1

    # Native dt is 0.05 s. frameskip=8 → 0.4 s.
    ob_horizon: int = 8
    pred_horizon: int = 12
    frameskip: int = 8
    stride: int = 8

    hidden_dim: int = 256
    z_dim: int = 64
    obs_dim: int = OBS_DIM

    learning_rate: float = 1e-4
    batch_size: int = 32
    epochs: int = 100
    val_fraction: float = 0.1
    num_workers: int = 0
    seed: int = 1

    aux_weight: float = 1.0
    max_agents: int = 10

    robot_centric: bool = True
    augment: bool = True
