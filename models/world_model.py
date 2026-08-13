"""Agent encoder–decoder world model.

Encoder: agent kinematics history → latent ``z``.
Decoder: ``z`` → next pedestrian trajectory (xy over the prediction horizon).
Aux head: ``z`` → next-step fields from ``*_targets.npz``
(``v0``, ``dvel``, ``agility``, ``noise``, ``robot_force``, ``social_force``).

Inputs are kinematics only (no forces, no GT BLINC factors).
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.config import AUX_SCALAR, AUX_VEC2, OBS_DIM


class AgentEncoder(nn.Module):
    """History ``(H, B, N, obs_dim)`` → latent ``(B, N, z_dim)``."""

    def __init__(self, obs_dim: int, hidden_dim: int, z_dim: int):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU6(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU6(),
        )
        self.rnn = nn.GRU(hidden_dim, hidden_dim)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, z_dim),
            nn.ReLU6(),
            nn.Linear(z_dim, z_dim),
        )

    def forward(self, hist: torch.Tensor, ped_mask: torch.Tensor) -> torch.Tensor:
        hist = torch.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)
        h_len, b, n, _ = hist.shape
        x = self.in_proj(hist).reshape(h_len, b * n, -1)
        self.rnn.flatten_parameters()
        _, h = self.rnn(x)
        z = self.out(h[-1]).view(b, n, -1)
        return z * ped_mask.unsqueeze(-1).to(z.dtype)


class TrajDecoder(nn.Module):
    """Latent ``z`` → future xy ``(T, B, N, 2)``, teacher-free unroll from last obs xy."""

    def __init__(self, z_dim: int, hidden_dim: int, horizon: int):
        super().__init__()
        self.horizon = int(horizon)
        self.init = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.ReLU6(),
        )
        self.rnn = nn.GRU(z_dim, hidden_dim)
        self.dxy = nn.Linear(hidden_dim, 2)

    def forward(self, z: torch.Tensor, last_xy: torch.Tensor) -> torch.Tensor:
        last_xy = torch.nan_to_num(last_xy, nan=0.0, posinf=0.0, neginf=0.0)
        b, n, _ = z.shape
        zf = z.reshape(b * n, -1)
        h = self.init(zf).unsqueeze(0)
        self.rnn.flatten_parameters()
        deltas = []
        inp = zf.unsqueeze(0)
        for _ in range(self.horizon):
            out, h = self.rnn(inp, h)
            deltas.append(self.dxy(out.squeeze(0)))
        d = torch.stack(deltas, 0)
        traj = last_xy.reshape(1, b * n, 2) + torch.cumsum(d, 0)
        return traj.view(self.horizon, b, n, 2)


class AuxHead(nn.Module):
    """Latent ``z`` → next-step target-npz fields."""

    def __init__(self, z_dim: int, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.ReLU6(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU6(),
        )
        self.scalar = nn.ModuleDict({k: nn.Linear(hidden_dim, 1) for k in AUX_SCALAR})
        self.vec2 = nn.ModuleDict({k: nn.Linear(hidden_dim, 2) for k in AUX_VEC2})

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.mlp(z)
        out: Dict[str, torch.Tensor] = {}
        for k, layer in self.scalar.items():
            out[k] = layer(h).squeeze(-1)
        for k, layer in self.vec2.items():
            out[k] = layer(h)
        return out


class AgentWorldModel(nn.Module):
    """Encode agent history, decode next traj, predict next-step target npz fields from ``z``."""

    def __init__(
        self,
        horizon: int,
        hidden_dim: int = 256,
        z_dim: int = 64,
        obs_dim: int = OBS_DIM,
        aux_weight: float = 1.0,
    ):
        super().__init__()
        self.horizon = int(horizon)
        self.aux_weight = float(aux_weight)
        self.encoder = AgentEncoder(obs_dim, hidden_dim, z_dim)
        self.decoder = TrajDecoder(z_dim, hidden_dim, horizon)
        self.aux_head = AuxHead(z_dim, hidden_dim)

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(batch["agent_hist"], batch["ped_mask"])

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        z = self.encode(batch)
        traj = self.decoder(z, batch["last_xy"])
        aux = self.aux_head(z)
        return {"traj": traj, "z": z, **{f"aux_{k}": v for k, v in aux.items()}}

    def _masked_mean(self, err: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        while mask.dim() < err.dim():
            mask = mask.unsqueeze(-1)
        ok = mask.expand_as(err).bool() & torch.isfinite(err)
        if not bool(ok.any()):
            return err.new_zeros(())
        return err[ok].mean()

    def learn(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = self.forward(batch)
        mask = batch["ped_mask"]
        rec = self._masked_mean((out["traj"] - batch["ped_fut"]).square(), mask.unsqueeze(0))

        aux_terms = {}
        aux_sum = rec.new_zeros(())
        n_aux = 0
        for k in AUX_SCALAR:
            pred, tgt = out[f"aux_{k}"], batch[f"aux_{k}"]
            ok = mask & torch.isfinite(tgt)
            aux_terms[f"aux_{k}"] = self._masked_mean(
                F.smooth_l1_loss(pred, torch.nan_to_num(tgt), reduction="none"), ok
            )
            aux_sum = aux_sum + aux_terms[f"aux_{k}"]
            n_aux += 1
        for k in AUX_VEC2:
            pred, tgt = out[f"aux_{k}"], batch[f"aux_{k}"]
            ok = mask & torch.isfinite(tgt).all(dim=-1)
            aux_terms[f"aux_{k}"] = self._masked_mean(
                F.smooth_l1_loss(pred, torch.nan_to_num(tgt), reduction="none"),
                ok.unsqueeze(-1),
            )
            aux_sum = aux_sum + aux_terms[f"aux_{k}"]
            n_aux += 1
        aux = aux_sum / max(n_aux, 1)
        loss = rec + self.aux_weight * aux
        return {"loss": loss, "rec": rec, "aux": aux, **aux_terms}


# Back-compat alias used by train.py
SocialNavWorldModel = AgentWorldModel
