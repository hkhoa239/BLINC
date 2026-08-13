"""Eval ckpt-best.pt and write GT vs pred visualizations.

Usage:
    PYTHONPATH=. python scripts/viz_eval.py \\
        --ckpt outputs/agent_wm/ckpt-best.pt --out outputs/viz

Plots:
    outputs/viz/traj_gt_vs_pred.png
    outputs/viz/corr_speed_agility_force_noise.png
    outputs/viz/tsne_latent.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.config import REPO_ROOT as CFG_ROOT, WorldModelConfig
from models.dataset import BlincWorldDataset, assign_split_keys, collate_world
from models.world_model import AgentWorldModel


def _move(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def _build_model(cfg: WorldModelConfig, device: torch.device) -> AgentWorldModel:
    model = AgentWorldModel(
        horizon=cfg.pred_horizon,
        hidden_dim=cfg.hidden_dim,
        z_dim=cfg.z_dim,
        obs_dim=cfg.obs_dim,
        aux_weight=cfg.aux_weight,
    )
    return model.to(device)


def _pearson(gt: np.ndarray, pred: np.ndarray) -> float:
    ok = np.isfinite(gt) & np.isfinite(pred)
    if ok.sum() < 3:
        return float("nan")
    g, p = gt[ok], pred[ok]
    if g.std() < 1e-12 or p.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(g, p)[0, 1])


@torch.no_grad()
def collect_predictions(
    model: AgentWorldModel,
    loader: DataLoader,
    device: torch.device,
    max_scenes: int = 16,
) -> Dict[str, np.ndarray]:
    model.eval()
    hist_xy, fut, pred, last, mask = [], [], [], [], []
    aux_gt: Dict[str, List[np.ndarray]] = {
        k: [] for k in ("v0", "agility", "noise", "robot_force", "social_force")
    }
    aux_pr: Dict[str, List[np.ndarray]] = {k: [] for k in aux_gt}
    zs: List[np.ndarray] = []
    n_scenes = 0

    for batch in loader:
        batch = _move(batch, device)
        out = model(batch)
        m = batch["ped_mask"].cpu().numpy()
        bsz = m.shape[0]
        if n_scenes < max_scenes:
            take = min(bsz, max_scenes - n_scenes)
            hist_xy.append(batch["agent_hist"][:, :take, ..., :2].cpu().numpy())
            fut.append(batch["ped_fut"][:, :take].cpu().numpy())
            pred.append(out["traj"][:, :take].cpu().numpy())
            last.append(batch["last_xy"][:take].cpu().numpy())
            mask.append(m[:take])
            n_scenes += take
        for k in aux_gt:
            gt = batch[f"aux_{k}"].cpu().numpy()
            pr = out[f"aux_{k}"].cpu().numpy()
            aux_gt[k].append(gt[m])
            aux_pr[k].append(pr[m])
        zs.append(out["z"].cpu().numpy()[m])

    packed = {
        "hist_xy": np.concatenate(hist_xy, axis=1) if hist_xy else np.zeros((0, 0, 0, 2)),
        "fut": np.concatenate(fut, axis=1) if fut else np.zeros((0, 0, 0, 2)),
        "pred": np.concatenate(pred, axis=1) if pred else np.zeros((0, 0, 0, 2)),
        "last": np.concatenate(last, axis=0) if last else np.zeros((0, 0, 2)),
        "mask": np.concatenate(mask, axis=0) if mask else np.zeros((0, 0), dtype=bool),
    }
    for k in aux_gt:
        packed[f"gt_{k}"] = np.concatenate(aux_gt[k], axis=0) if aux_gt[k] else np.zeros((0,))
        packed[f"pr_{k}"] = np.concatenate(aux_pr[k], axis=0) if aux_pr[k] else np.zeros((0,))
    packed["z"] = np.concatenate(zs, axis=0) if zs else np.zeros((0, 1))
    return packed


def plot_trajectories(data: Dict[str, np.ndarray], out_path: Path, n_show: int = 12) -> None:
    hist, fut, pred, mask = data["hist_xy"], data["fut"], data["pred"], data["mask"]
    n_scenes = min(n_show, mask.shape[0])
    cols = 4
    rows = int(np.ceil(n_scenes / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows), squeeze=False)
    for i in range(rows * cols):
        ax = axes[i // cols][i % cols]
        ax.set_aspect("equal", adjustable="box")
        ax.axhline(0, color="0.85", lw=0.6)
        ax.axvline(0, color="0.85", lw=0.6)
        if i >= n_scenes:
            ax.axis("off")
            continue
        agents = np.where(mask[i])[0]
        for j, a in enumerate(agents):
            hxy = hist[:, i, a]
            gxy = np.vstack([hxy[-1:], fut[:, i, a]])
            pxy = np.vstack([hxy[-1:], pred[:, i, a]])
            ax.plot(hxy[:, 0], hxy[:, 1], color="0.45", lw=1.4, marker="o", ms=2.5)
            ax.plot(gxy[:, 0], gxy[:, 1], color="C0", lw=1.8, marker="o", ms=3, label="GT future" if j == 0 else None)
            ax.plot(pxy[:, 0], pxy[:, 1], color="C3", lw=1.6, ls="--", marker="x", ms=4, label="pred" if j == 0 else None)
        ax.scatter([0], [0], c="k", s=36, marker="s", zorder=5, label="robot t")
        ax.set_title(f"scene {i}  n={len(agents)}", fontsize=9)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7, loc="best")
    fig.suptitle("Actual vs predicted pedestrian trajectories (robot-centric)", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _scatter_panel(ax, gt: np.ndarray, pr: np.ndarray, title: str, xlabel: str) -> float:
    gt = np.asarray(gt, dtype=np.float64).reshape(-1)
    pr = np.asarray(pr, dtype=np.float64).reshape(-1)
    ok = np.isfinite(gt) & np.isfinite(pr)
    gt, pr = gt[ok], pr[ok]
    r = _pearson(gt, pr)
    if gt.size == 0:
        ax.set_title(f"{title}  (no data)")
        return r
    ax.scatter(gt, pr, s=6, alpha=0.25, c="C0", linewidths=0)
    lo = float(np.nanmin([gt.min(), pr.min()]))
    hi = float(np.nanmax([gt.max(), pr.max()]))
    pad = 0.05 * (hi - lo + 1e-6)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, label="y = x")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"actual {xlabel}")
    ax.set_ylabel(f"predicted {xlabel}")
    ax.set_title(f"{title}  r = {r:.3f}")
    ax.legend(fontsize=7, loc="upper left")
    return r


def plot_correlations(data: Dict[str, np.ndarray], out_path: Path) -> Dict[str, float]:
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 9.0))
    stats = {}
    stats["speed"] = _scatter_panel(axes[0, 0], data["gt_v0"], data["pr_v0"], "Speed (v0)", "speed [m/s]")
    stats["agility"] = _scatter_panel(
        axes[0, 1], data["gt_agility"], data["pr_agility"], "Agility", "agility [m/s²]"
    )
    gt_f = np.linalg.norm(np.nan_to_num(data["gt_robot_force"]), axis=-1)
    pr_f = np.linalg.norm(np.nan_to_num(data["pr_robot_force"]), axis=-1)
    # restore nans where GT force was non-finite
    bad = ~np.isfinite(data["gt_robot_force"]).all(axis=-1)
    gt_f = gt_f.astype(np.float64)
    gt_f[bad] = np.nan
    stats["force"] = _scatter_panel(axes[1, 0], gt_f, pr_f, "Robot force ‖F‖", "‖F_robot‖")
    stats["noise"] = _scatter_panel(axes[1, 1], data["gt_noise"], data["pr_noise"], "Noise", "noise [rad]")
    fig.suptitle("Actual vs predicted next-step targets", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return stats


def plot_tsne(data: Dict[str, np.ndarray], out_path: Path, max_points: int = 4000, seed: int = 1) -> None:
    """2D t-SNE of encoder latents ``z``, colored by next-step GT attributes."""
    from sklearn.manifold import TSNE

    z = np.asarray(data["z"], dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 10:
        return
    n = z.shape[0]
    rng = np.random.RandomState(seed)
    idx = rng.choice(n, size=max_points, replace=False) if n > max_points else np.arange(n)

    z_s = z[idx]
    speed = np.asarray(data["gt_v0"], dtype=np.float64).reshape(-1)[idx]
    agility = np.asarray(data["gt_agility"], dtype=np.float64).reshape(-1)[idx]
    noise = np.asarray(data["gt_noise"], dtype=np.float64).reshape(-1)[idx]
    force = np.linalg.norm(np.nan_to_num(data["gt_robot_force"]), axis=-1).astype(np.float64)
    force_bad = ~np.isfinite(data["gt_robot_force"]).all(axis=-1)
    force[force_bad] = np.nan
    force = force[idx]

    perp = float(min(30, max(5, (len(idx) - 1) // 4)))
    tsne_kw = dict(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=seed)
    try:
        embed = TSNE(max_iter=750, **tsne_kw).fit_transform(z_s)
    except TypeError:
        embed = TSNE(n_iter=750, **tsne_kw).fit_transform(z_s)

    panels = [
        ("Speed (v0) [m/s]", speed, "viridis"),
        ("Agility [m/s²]", agility, "plasma"),
        ("Robot force ‖F‖", force, "cividis"),
        ("Noise [rad]", noise, "magma"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 9.2))
    for ax, (title, color, cmap) in zip(axes.ravel(), panels):
        c = np.asarray(color, dtype=np.float64)
        finite = np.isfinite(c)
        if finite.any():
            lo, hi = np.nanpercentile(c[finite], [2, 98])
            if hi <= lo:
                hi = lo + 1e-6
        else:
            lo, hi = 0.0, 1.0
        sc = ax.scatter(
            embed[finite, 0],
            embed[finite, 1],
            c=c[finite],
            cmap=cmap,
            vmin=lo,
            vmax=hi,
            s=8,
            alpha=0.7,
            linewidths=0,
        )
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(f"t-SNE of encoder latent z  (n={len(idx)}, dim={z.shape[1]})", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def visualize_checkpoint(
    ckpt_path: Path,
    out_dir: Path,
    *,
    cfg: Optional[WorldModelConfig] = None,
    loader: Optional[DataLoader] = None,
    model: Optional[AgentWorldModel] = None,
    device: Optional[torch.device] = None,
    max_scenes: int = 12,
) -> Dict[str, float]:
    ckpt_path = Path(ckpt_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if cfg is None:
        cfg = WorldModelConfig()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model is None:
        model = _build_model(cfg, device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
    else:
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
    model.eval()

    own_loader = loader is None
    if loader is None:
        _, val_keys, _ = assign_split_keys(
            cfg.data_root,
            cfg.folders,
            cfg.val_fraction,
            cfg.seed,
            test_fraction=cfg.test_fraction,
            exclude_noint=cfg.exclude_noint,
        )
        val_ds = BlincWorldDataset(
            cfg.data_root,
            cfg.folders,
            cfg,
            split="val",
            split_keys=val_keys,
            augment=False,
            seed=cfg.seed,
        )
        loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=collate_world,
            num_workers=0,
        )

    data = collect_predictions(model, loader, device, max_scenes=max_scenes)
    plot_trajectories(data, out_dir / "traj_gt_vs_pred.png", n_show=max_scenes)
    stats = plot_correlations(data, out_dir / "corr_speed_agility_force_noise.png")
    plot_tsne(data, out_dir / "tsne_latent.png")
    stats_path = out_dir / "corr_stats.txt"
    lines = [f"ckpt {ckpt_path}", *[f"{k} r={v:.4f}" for k, v in stats.items()]]
    stats_path.write_text("\n".join(lines) + "\n")
    return stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize ckpt-best predictions")
    p.add_argument("--ckpt", type=Path, default=CFG_ROOT / "outputs" / "agent_wm" / "ckpt-best.pt")
    p.add_argument("--out", type=Path, default=CFG_ROOT / "outputs" / "viz")
    p.add_argument("--name", type=str, default="agent_wm")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--max_scenes", type=int, default=12)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = WorldModelConfig()
    cfg.train_name = args.name
    cfg.output_dir = cfg.output_root / cfg.train_name
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"eval {args.ckpt} -> {args.out}  device={device}", flush=True)
    stats = visualize_checkpoint(args.ckpt, args.out, cfg=cfg, device=device, max_scenes=args.max_scenes)
    print("wrote", args.out / "traj_gt_vs_pred.png")
    print("wrote", args.out / "corr_speed_agility_force_noise.png")
    print("wrote", args.out / "tsne_latent.png")
    for k, v in stats.items():
        print(f"  {k} r={v:.4f}")


if __name__ == "__main__":
    main()
