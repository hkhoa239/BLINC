"""Train / eval the agent encoder–decoder world model.

Usage:
    PYTHONPATH=. python -m models.train --device cuda --name agent_wm
    PYTHONPATH=. python -m models.train --test_only --ckpt outputs/agent_wm/ckpt-best.pt
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, TextIO

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.config import ALL_FOLDERS, WorldModelConfig
from models.dataset import (
    BlincWorldDataset,
    assign_split_keys,
    collate_world,
)
from models.world_model import AgentWorldModel
from scripts.viz_eval import visualize_checkpoint


class RunLogger:
    """Tee print lines to stdout and ``outputs/{train_name}/train_log.txt``."""

    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = log_path
        self.fp: TextIO = log_path.open("a", encoding="utf-8")

    def log(self, msg: str = "") -> None:
        print(msg, flush=True)
        self.fp.write(msg + "\n")
        self.fp.flush()

    def close(self) -> None:
        self.fp.close()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def ade_fde(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """pred: (T,B,N,2); mask: (B,N). Returns per-agent ADE/FDE."""
    err = (pred - gt).norm(dim=-1)
    err = err.masked_fill(~mask.unsqueeze(0), float("nan"))
    ade = torch.nanmean(err, dim=0)
    fde = err[-1]
    return ade, fde


@torch.no_grad()
def evaluate(
    model: AgentWorldModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    ades, fdes = [], []
    for batch in loader:
        batch = _move(batch, device)
        pred = model(batch)["traj"]
        ade, fde = ade_fde(pred, batch["ped_fut"], batch["ped_mask"])
        valid = batch["ped_mask"]
        ades.append(ade[valid].detach().cpu())
        fdes.append(fde[valid].detach().cpu())
    if not ades:
        return {"ade": float("nan"), "fde": float("nan")}
    return {
        "ade": torch.cat(ades).mean().item(),
        "fde": torch.cat(fdes).mean().item(),
    }


def train_one_epoch(
    model: AgentWorldModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    totals: Dict[str, float] = {}
    n = 0
    for batch in loader:
        batch = _move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        losses = model.learn(batch)
        if not torch.isfinite(losses["loss"]):
            optimizer.zero_grad(set_to_none=True)
            continue
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        n += 1
        for k, v in losses.items():
            if torch.isfinite(v):
                totals[k] = totals.get(k, 0.0) + float(v.detach())
    return {k: v / max(n, 1) for k, v in totals.items()}


def save_ckpt(
    path: Path,
    model: AgentWorldModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    cfg: WorldModelConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "cfg": cfg.__dict__,
        },
        path,
    )


def build_model(cfg: WorldModelConfig, device: torch.device) -> AgentWorldModel:
    model = AgentWorldModel(
        horizon=cfg.pred_horizon,
        hidden_dim=cfg.hidden_dim,
        z_dim=cfg.z_dim,
        obs_dim=cfg.obs_dim,
        aux_weight=cfg.aux_weight,
    )
    return model.to(device)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train social-nav world model")
    p.add_argument("--name", type=str, default="agent_wm", help="Run name; logs go to outputs/{name}/")
    p.add_argument("--output_dir", type=Path, default=None, help="Override outputs/{name}/")
    p.add_argument("--data_root", type=Path, default=None)
    p.add_argument("--ckpt_dir", type=Path, default=None)
    p.add_argument("--ckpt", type=Path, default=None, help="Load this checkpoint")
    p.add_argument("--folders", nargs="+", default=list(ALL_FOLDERS))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--ob_horizon", type=int, default=None)
    p.add_argument("--pred_horizon", type=int, default=None)
    p.add_argument("--frameskip", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--test_only", action="store_true")
    p.add_argument("--max_train_windows", type=int, default=None)
    return p.parse_args()


def apply_args(cfg: WorldModelConfig, args: argparse.Namespace) -> WorldModelConfig:
    if args.data_root is not None:
        cfg.data_root = args.data_root
    cfg.train_name = str(args.name)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    else:
        cfg.output_dir = cfg.output_root / cfg.train_name
    if args.ckpt_dir is not None:
        cfg.ckpt_dir = args.ckpt_dir
    else:
        cfg.ckpt_dir = cfg.output_dir
    cfg.folders = list(args.folders)
    for src, dst in [
        ("epochs", "epochs"),
        ("batch_size", "batch_size"),
        ("lr", "learning_rate"),
        ("ob_horizon", "ob_horizon"),
        ("pred_horizon", "pred_horizon"),
        ("frameskip", "frameskip"),
        ("seed", "seed"),
        ("num_workers", "num_workers"),
    ]:
        val = getattr(args, src)
        if val is not None:
            setattr(cfg, dst, val)
    return cfg


def main() -> None:
    args = parse_args()
    cfg = apply_args(WorldModelConfig(), args)
    seed_all(cfg.seed)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(cfg.output_dir / "train_log.txt")
    logger.log(f"===== {datetime.now().isoformat(timespec='seconds')}  {cfg.train_name} =====")
    logger.log(f"output_dir {cfg.output_dir}")

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train_keys, val_keys, test_keys = assign_split_keys(
        cfg.data_root,
        cfg.folders,
        cfg.val_fraction,
        cfg.seed,
        test_fraction=cfg.test_fraction,
        exclude_noint=cfg.exclude_noint,
    )
    logger.log(
        f"Building datasets from {len(cfg.folders)} folders "
        f"(skip _noint={cfg.exclude_noint}) | "
        f"keys train/val/test {len(train_keys)}/{len(val_keys)}/{len(test_keys)}"
    )
    train_ds = BlincWorldDataset(
        cfg.data_root,
        cfg.folders,
        cfg,
        split="train",
        split_keys=train_keys,
        augment=cfg.augment,
        seed=cfg.seed,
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
    test_ds = BlincWorldDataset(
        cfg.data_root,
        cfg.folders,
        cfg,
        split="test",
        split_keys=test_keys,
        augment=False,
        seed=cfg.seed,
    )
    if args.max_train_windows is not None:
        train_ds.index = train_ds.index[: args.max_train_windows]

    loader_kw = dict(
        batch_size=cfg.batch_size,
        collate_fn=collate_world,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kw)

    model = build_model(cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    start_epoch = 0
    best_ade = float("inf")

    ckpt_path: Optional[Path] = args.ckpt
    if ckpt_path is not None and ckpt_path.is_file():
        logger.log(f"Loading checkpoint {ckpt_path}")
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        if "optimizer" in state and not args.test_only:
            optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state.get("epoch", 0))
        best_ade = float(state.get("metrics", {}).get("ade", best_ade))

    n_params = sum(p.numel() for p in model.parameters())
    logger.log(
        f"Device {device} | params {n_params/1e6:.2f}M | "
        f"train {len(train_ds)} val {len(val_ds)} test {len(test_ds)}"
    )

    try:
        if args.test_only:
            metrics = evaluate(model, test_loader, device)
            logger.log(f"test ADE {metrics['ade']:.4f}  FDE {metrics['fde']:.4f}")
            return

        cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(start_epoch + 1, cfg.epochs + 1):
            t0 = time.time()
            train_losses = train_one_epoch(model, train_loader, optimizer, device)
            val_metrics = evaluate(model, val_loader, device)
            dt = time.time() - t0
            line = (
                f"epoch {epoch:4d}/{cfg.epochs}  "
                f"loss {train_losses.get('loss', 0):.4f}  "
                f"rec {train_losses.get('rec', 0):.4f}  "
                f"aux {train_losses.get('aux', 0):.4f}  "
                f"val ADE {val_metrics['ade']:.4f}  FDE {val_metrics['fde']:.4f}  "
                f"({dt:.1f}s)"
            )
            logger.log(line)
            save_ckpt(cfg.ckpt_dir / "ckpt-last.pt", model, optimizer, epoch, val_metrics, cfg)
            if val_metrics["ade"] < best_ade:
                best_ade = val_metrics["ade"]
                save_ckpt(cfg.ckpt_dir / "ckpt-best.pt", model, optimizer, epoch, val_metrics, cfg)
                logger.log(f"  saved best ADE {best_ade:.4f}")
                try:
                    viz_dir = REPO_ROOT / "outputs" / "viz"
                    stats = visualize_checkpoint(
                        cfg.ckpt_dir / "ckpt-best.pt",
                        viz_dir,
                        cfg=cfg,
                        loader=val_loader,
                        model=model,
                        device=device,
                    )
                    logger.log(
                        "  viz "
                        + "  ".join(f"{k} r={v:.3f}" for k, v in stats.items())
                        + f"  -> {viz_dir}"
                    )
                except Exception as exc:
                    logger.log(f"  viz failed: {exc}")

        logger.log("Evaluating best checkpoint on held-out episodes...")
        best_path = cfg.ckpt_dir / "ckpt-best.pt"
        if best_path.is_file():
            state = torch.load(best_path, map_location=device)
            model.load_state_dict(state["model"])
        metrics = evaluate(model, test_loader, device)
        logger.log(f"test ADE {metrics['ade']:.4f}  FDE {metrics['fde']:.4f}")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
