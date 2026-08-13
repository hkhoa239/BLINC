"""BLINC Arena history→future windows for the agent world model.

Follows ``data/README.md``:
- uses every curated folder except twin ``_noint`` episodes
- split by episode stem
- history uses ``inp_*`` frames ``<= t`` only (kinematics, no forces / GT factors)
- decoder target: future agent xy; aux target: next-step fields from ``*_targets.npz``
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from models.config import AUX_KEYS, AUX_SCALAR, AUX_VEC2, OBS_DIM, WorldModelConfig

_TWIN_RE = re.compile(r"_(\d+)_(int|noint)_ep\d+", re.IGNORECASE)
_SCENARIO_RE = re.compile(r"_(\d+)_ep\d+", re.IGNORECASE)


def episode_split_key(folder: str, stem: str) -> str:
    m = _TWIN_RE.search(stem)
    if m:
        return f"{folder}:{m.group(1)}"
    m = _SCENARIO_RE.search(stem)
    if m:
        return f"{folder}:{m.group(1)}"
    return f"{folder}:{stem}"


def is_noint_stem(stem: str) -> bool:
    return "_noint_" in stem.lower() or stem.lower().endswith("_noint")


def discover_episodes(
    data_root: Path,
    folders: Sequence[str],
    exclude_noint: bool = True,
) -> List[Tuple[str, str, Path]]:
    found: List[Tuple[str, str, Path]] = []
    for folder in folders:
        raw = Path(data_root) / folder / "raw"
        if not raw.is_dir():
            continue
        for inp in sorted(raw.glob("*_inputs.npz")):
            stem = inp.name[: -len("_inputs.npz")]
            if exclude_noint and is_noint_stem(stem):
                continue
            tgt = raw / f"{stem}_targets.npz"
            if tgt.is_file():
                found.append((folder, stem, raw))
    return found


def _rotate(xy: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(-yaw), np.sin(-yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return xy @ rot.T


def _agent_obs(
    ped_xy: np.ndarray,
    ped_vel: np.ndarray,
    ped_yaw: np.ndarray,
    ped_dvel: np.ndarray,
    robot_xy: np.ndarray,
    robot_vel: np.ndarray,
) -> np.ndarray:
    """Build (H, N, OBS_DIM) kinematics observation. Arrays are already in model frame."""
    rel_xy = ped_xy - robot_xy[:, None, :]
    rel_vel = ped_vel - robot_vel[:, None, :]
    dist = np.linalg.norm(rel_xy, axis=-1, keepdims=True)
    speed = np.linalg.norm(ped_vel, axis=-1, keepdims=True)
    yaw = ped_yaw
    obs = np.concatenate(
        [
            ped_xy,
            ped_vel,
            rel_xy,
            rel_vel,
            dist,
            speed,
            ped_dvel[..., None],
            np.sin(yaw)[..., None],
            np.cos(yaw)[..., None],
        ],
        axis=-1,
    )
    assert obs.shape[-1] == OBS_DIM
    return obs.astype(np.float32)


@dataclass
class EpisodeArrays:
    stem: str
    folder: str
    ped_xy: np.ndarray
    ped_vel: np.ndarray
    ped_yaw: np.ndarray
    ped_dvel: np.ndarray
    valid: np.ndarray
    robot_xy: np.ndarray
    robot_vel: np.ndarray
    robot_yaw: np.ndarray
    tgt_v0: np.ndarray
    tgt_dvel: np.ndarray
    tgt_agility: np.ndarray
    tgt_noise: np.ndarray
    tgt_robot_force: np.ndarray
    tgt_social_force: np.ndarray


def _scatter(dst: np.ndarray, fr: np.ndarray, col: np.ndarray, src: np.ndarray) -> None:
    dst[fr, col] = src


def load_episode(raw_dir: Path, stem: str) -> Optional[EpisodeArrays]:
    inp = np.load(raw_dir / f"{stem}_inputs.npz")
    tgt = np.load(raw_dir / f"{stem}_targets.npz")
    raw_path = raw_dir / f"{stem}.npz"
    if not raw_path.is_file():
        return None
    raw = np.load(raw_path)

    robot_xy = np.nan_to_num(np.asarray(raw["robot_state"][:, :2], dtype=np.float32))
    robot_yaw = np.nan_to_num(np.asarray(raw["robot_state"][:, 2], dtype=np.float32))
    robot_vel = np.nan_to_num(np.asarray(raw["robot_state"][:, 3:5], dtype=np.float32))
    t_ep = int(robot_xy.shape[0])

    ag_id = np.asarray(inp["ag_id"])
    ag_frame = np.asarray(inp["ag_frame"])
    _, col = np.unique(ag_id, return_inverse=True)
    n = int(col.max()) + 1 if col.size else 0
    if n == 0:
        return None

    ok = (ag_frame >= 0) & (ag_frame < t_ep)
    fr = ag_frame[ok].astype(np.int64)
    c = col[ok].astype(np.int64)

    ped_xy = np.zeros((t_ep, n, 2), dtype=np.float32)
    ped_vel = np.zeros((t_ep, n, 2), dtype=np.float32)
    ped_yaw = np.zeros((t_ep, n), dtype=np.float32)
    ped_dvel = np.zeros((t_ep, n), dtype=np.float32)
    valid = np.zeros((t_ep, n), dtype=bool)
    tgt_v0 = np.zeros((t_ep, n), dtype=np.float32)
    tgt_dvel = np.zeros((t_ep, n), dtype=np.float32)
    tgt_agility = np.zeros((t_ep, n), dtype=np.float32)
    tgt_noise = np.zeros((t_ep, n), dtype=np.float32)
    tgt_robot_force = np.zeros((t_ep, n, 2), dtype=np.float32)
    tgt_social_force = np.zeros((t_ep, n, 2), dtype=np.float32)

    tgt_ok = (np.asarray(inp["inp_valid"]) == 1) & (np.asarray(tgt["tgt_valid"]) == 1)
    _scatter(ped_xy, fr, c, np.nan_to_num(np.asarray(inp["inp_ped_xy"], dtype=np.float32)[ok]))
    _scatter(ped_vel, fr, c, np.nan_to_num(np.asarray(inp["inp_ped_vel"], dtype=np.float32)[ok]))
    _scatter(ped_yaw, fr, c, np.nan_to_num(np.asarray(inp["inp_ped_yaw"], dtype=np.float32)[ok]))
    _scatter(ped_dvel, fr, c, np.nan_to_num(np.asarray(inp["inp_ped_dvel"], dtype=np.float32)[ok]))
    _scatter(valid, fr, c, tgt_ok[ok])
    _scatter(tgt_v0, fr, c, np.asarray(tgt["tgt_v0"], dtype=np.float32)[ok])
    _scatter(tgt_dvel, fr, c, np.asarray(tgt["tgt_dvel"], dtype=np.float32)[ok])
    _scatter(tgt_agility, fr, c, np.asarray(tgt["tgt_agility"], dtype=np.float32)[ok])
    _scatter(tgt_noise, fr, c, np.asarray(tgt["tgt_noise"], dtype=np.float32)[ok])
    _scatter(tgt_robot_force, fr, c, np.asarray(tgt["tgt_robot_force"], dtype=np.float32)[ok])
    _scatter(tgt_social_force, fr, c, np.asarray(tgt["tgt_social_force"], dtype=np.float32)[ok])

    return EpisodeArrays(
        stem=stem,
        folder=raw_dir.parent.name,
        ped_xy=ped_xy,
        ped_vel=ped_vel,
        ped_yaw=ped_yaw,
        ped_dvel=ped_dvel,
        valid=valid,
        robot_xy=robot_xy,
        robot_vel=robot_vel,
        robot_yaw=robot_yaw,
        tgt_v0=tgt_v0,
        tgt_dvel=tgt_dvel,
        tgt_agility=tgt_agility,
        tgt_noise=tgt_noise,
        tgt_robot_force=tgt_robot_force,
        tgt_social_force=tgt_social_force,
    )


class BlincWorldDataset(Dataset):
    """Per-scene windows: agent history → future xy + next-step target npz fields."""

    def __init__(
        self,
        data_root: Path,
        folders: Sequence[str],
        cfg: WorldModelConfig,
        split: str = "train",
        split_keys: Optional[Sequence[str]] = None,
        augment: bool = False,
        seed: int = 1,
    ):
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.augment = bool(augment)
        self.rng = np.random.RandomState(seed)

        refs = discover_episodes(data_root, folders, exclude_noint=cfg.exclude_noint)
        if split_keys is not None:
            keep = set(split_keys)
            refs = [r for r in refs if episode_split_key(r[0], r[1]) in keep]

        self.episodes: List[EpisodeArrays] = []
        self.index: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        h, p, skip = cfg.ob_horizon, cfg.pred_horizon, cfg.frameskip
        span = (h + p - 1) * skip
        hist_off = np.arange(h, dtype=np.int64) * skip
        fut_off = h * skip + np.arange(p, dtype=np.int64) * skip
        win_off = np.concatenate([hist_off, fut_off])

        print(f"  [{split}] loading {len(refs)} episodes...", flush=True)
        for i, (_folder, stem, raw_dir) in enumerate(refs, 1):
            ep = load_episode(raw_dir, stem)
            if ep is None:
                continue
            ep_i = len(self.episodes)
            t_ep, n = ep.valid.shape
            if n == 0 or t_ep <= span:
                continue
            self.episodes.append(ep)
            t0 = np.arange(0, t_ep - span, cfg.stride, dtype=np.int64)
            idx = t0[:, None] + win_off[None, :]
            agent_ok = ep.valid[idx].all(axis=1)
            keep_w = agent_ok.any(axis=1)
            for t0_i, ok_i in zip(t0[keep_w], agent_ok[keep_w]):
                self.index.append((ep_i, t0_i + hist_off, t0_i + fut_off, ok_i))
            if i == 1 or i % 50 == 0 or i == len(refs):
                print(
                    f"  [{split}] {i}/{len(refs)} episodes, {len(self.index)} windows",
                    flush=True,
                )

        print(
            f"  [{split}] {len(self.episodes)} episodes, {len(self.index)} windows "
            f"from {list(folders)}",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        ep_i, hist_idx, fut_idx, agent_ok = self.index[idx]
        ep = self.episodes[ep_i]
        cols = np.where(agent_ok)[0]
        n = len(cols)
        last = len(hist_idx) - 1

        ped_xy = ep.ped_xy[np.ix_(hist_idx, cols)].copy()
        ped_vel = ep.ped_vel[np.ix_(hist_idx, cols)].copy()
        ped_yaw = ep.ped_yaw[np.ix_(hist_idx, cols)].copy()
        ped_dvel = ep.ped_dvel[np.ix_(hist_idx, cols)].copy()
        fut_xy = ep.ped_xy[np.ix_(fut_idx, cols)].copy()
        robot_xy = ep.robot_xy[hist_idx].copy()
        robot_vel = ep.robot_vel[hist_idx].copy()
        robot_yaw = ep.robot_yaw[hist_idx].copy()

        last_fr = int(hist_idx[-1])
        aux = {
            "v0": ep.tgt_v0[last_fr, cols].copy(),
            "dvel": ep.tgt_dvel[last_fr, cols].copy(),
            "agility": ep.tgt_agility[last_fr, cols].copy(),
            "noise": ep.tgt_noise[last_fr, cols].copy(),
            "robot_force": ep.tgt_robot_force[last_fr, cols].copy(),
            "social_force": ep.tgt_social_force[last_fr, cols].copy(),
        }

        if self.cfg.robot_centric:
            origin = robot_xy[last].copy()
            yaw0 = float(robot_yaw[last])
            ped_xy = _rotate(ped_xy - origin, yaw0)
            fut_xy = _rotate(fut_xy - origin, yaw0)
            ped_vel = _rotate(ped_vel, yaw0)
            robot_xy = _rotate(robot_xy - origin, yaw0)
            robot_vel = _rotate(robot_vel, yaw0)
            ped_yaw = ped_yaw - yaw0
            aux["robot_force"] = _rotate(aux["robot_force"], yaw0)
            aux["social_force"] = _rotate(aux["social_force"], yaw0)

        if self.augment:
            if self.rng.randint(2):
                ped_xy[..., 1] *= -1
                fut_xy[..., 1] *= -1
                ped_vel[..., 1] *= -1
                robot_xy[..., 1] *= -1
                robot_vel[..., 1] *= -1
                ped_yaw = -ped_yaw
                aux["robot_force"][..., 1] *= -1
                aux["social_force"][..., 1] *= -1
            if self.rng.randint(2):
                s = float(self.rng.randn() * 0.05 + 1.0)
                ped_xy *= s
                fut_xy *= s
                ped_vel *= s
                robot_xy *= s
                robot_vel *= s
                aux["v0"] *= s
                aux["dvel"] *= s
                aux["agility"] *= s
                aux["robot_force"] *= s
                aux["social_force"] *= s

        agent_hist = _agent_obs(ped_xy, ped_vel, ped_yaw, ped_dvel, robot_xy, robot_vel)
        item: Dict[str, np.ndarray] = {
            "agent_hist": agent_hist,
            "last_xy": ped_xy[last].astype(np.float32),
            "ped_fut": fut_xy.astype(np.float32),
            "ped_mask": np.ones(n, dtype=np.bool_),
        }
        for k in AUX_SCALAR:
            item[f"aux_{k}"] = aux[k].astype(np.float32)
        for k in AUX_VEC2:
            item[f"aux_{k}"] = aux[k].astype(np.float32)
        return item


def collate_world(batch: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    h = batch[0]["agent_hist"].shape[0]
    t = batch[0]["ped_fut"].shape[0]
    max_n = max(item["agent_hist"].shape[1] for item in batch)
    b = len(batch)

    agent_hist = np.zeros((h, b, max_n, OBS_DIM), dtype=np.float32)
    last_xy = np.zeros((b, max_n, 2), dtype=np.float32)
    ped_fut = np.zeros((t, b, max_n, 2), dtype=np.float32)
    ped_mask = np.zeros((b, max_n), dtype=np.bool_)
    aux_np: Dict[str, np.ndarray] = {
        k: np.zeros((b, max_n) + ((2,) if k in AUX_VEC2 else ()), dtype=np.float32)
        for k in AUX_KEYS
    }

    for i, item in enumerate(batch):
        n = item["agent_hist"].shape[1]
        agent_hist[:, i, :n] = item["agent_hist"]
        last_xy[i, :n] = item["last_xy"]
        ped_fut[:, i, :n] = item["ped_fut"]
        ped_mask[i, :n] = True
        for k in AUX_KEYS:
            aux_np[k][i, :n] = item[f"aux_{k}"]

    to_t = lambda a, dtype=torch.float32: torch.as_tensor(a, dtype=dtype)
    out = {
        "agent_hist": to_t(agent_hist),
        "last_xy": to_t(last_xy),
        "ped_fut": to_t(ped_fut),
        "ped_mask": to_t(ped_mask, torch.bool),
    }
    for k in AUX_KEYS:
        out[f"aux_{k}"] = to_t(aux_np[k])
    return out


def assign_split_keys(
    data_root: Path,
    folders: Sequence[str],
    val_fraction: float,
    seed: int,
    test_fraction: float = 0.1,
    exclude_noint: bool = True,
) -> Tuple[List[str], List[str], List[str]]:
    refs = discover_episodes(data_root, folders, exclude_noint=exclude_noint)
    keys = sorted({episode_split_key(f, s) for f, s, _ in refs})
    rng = np.random.RandomState(seed)
    rng.shuffle(keys)
    n = len(keys)
    n_test = max(1, int(round(n * test_fraction))) if n and test_fraction > 0 else 0
    n_val = max(1, int(round(n * val_fraction))) if n and val_fraction > 0 else 0
    if n_test + n_val >= n and n > 2:
        n_test = max(1, n // 10)
        n_val = max(1, n // 10)
    test_keys = keys[:n_test]
    val_keys = keys[n_test : n_test + n_val]
    train_keys = keys[n_test + n_val :]
    return train_keys, val_keys, test_keys
