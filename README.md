# Social-nav world model

Agent encoder–decoder that predicts pedestrian motion from kinematics history on [BLINC Arena](data/README.md) trajectories (Jackal + pedestrians in Arena-Rosnav).

- **Encoder:** GRU over `H=8` history steps of 13-D kinematics → latent `z` (64-D).
- **Decoder:** `z` → 12-step future pedestrian xy (`frameskip=8` → 0.4 s between steps).
- **Aux head:** same `z` → next-step `v0`, `dvel`, `agility`, `noise`, `robot_force`, `social_force`.

Inputs are kinematics only (no forces, no GT BLINC factors). Twin `_noint` episodes are skipped.

---

## 1. Clone

```bash
git clone <this-repo>
cd social_nav
```

---

## 2. Download data

Dataset (scenario folders + `README.md` + `viz/`):

**https://drive.google.com/drive/folders/1FnA6RboVIrzWkzywSBDGgMeS7--C5Bxk**

Put the contents under `data/` so each scenario looks like `data/<folder>/raw/*_inputs.npz`.

### Option A — Drive UI

1. Open the folder link above.
2. Download the whole folder (zip).
3. Unzip so the layout matches:

```text
data/
  README.md
  viz/
  headon/raw/
  crossing/raw/
  overtaking/raw/
  converging/raw/
  headon_hh/raw/
  ...
  converging_rand_hh_react/raw/
```

If the zip unwraps as `data/data/headon/...`, flatten one level:

```bash
mv data/data/* data/ && rmdir data/data
```

### Option B — `gdown`

```bash
pip install gdown
mkdir -p data
gdown --folder --remaining-ok \
  "https://drive.google.com/drive/folders/1FnA6RboVIrzWkzywSBDGgMeS7--C5Bxk" \
  -O data
```

Large Drive folders sometimes hit quota / incomplete downloads. If that happens, use Option A.

### Check the layout

Training only needs `*_inputs.npz` + `*_targets.npz` beside each episode:

```bash
ls data/headon/raw/*_inputs.npz | head
test -f data/headon/raw/blinc_twin20_head_on_visible_0000_int_ep0000_targets.npz && echo ok
```

Expected scenario folders (16):

| Geometry | variants |
|---|---|
| `headon` | `_hh`, `_hh_react`, `_rand_hh_react` |
| `crossing` | `_hh`, `_hh_react`, `_rand_hh_react` |
| `overtaking` | `_hh`, `_hh_react`, `_rand_hh_react` |
| `converging` | `_hh`, `_hh_react`, `_rand_hh_react` |

Episode format, features, and split rules: [`data/README.md`](data/README.md).

---

## 3. Environment

Python 3.9+ with PyTorch (CUDA recommended). From the repo root:

```bash
pip install torch numpy matplotlib scikit-learn
```

Install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) if you train on GPU.

---

## 4. Train

Run from the repo root (`PYTHONPATH=.` is required):

```bash
PYTHONPATH=. python -m models.train --device cuda --name agent_wm
```

CPU:

```bash
PYTHONPATH=. python -m models.train --device cpu --name agent_wm
```

Defaults (`models/config.py`): 100 epochs, batch 32, lr `1e-4`, seed 1, 80/10/10 split **by episode key** (227 / 28 / 28 keys → ~19915 / 2419 / 2479 windows). All 16 curated folders; `_noint` twins dropped.

Outputs:

```text
outputs/agent_wm/train_log.txt
outputs/agent_wm/ckpt-best.pt    # lowest val ADE
outputs/agent_wm/ckpt-last.pt
```

A new best checkpoint also writes plots under `outputs/viz/`. Resume:

```bash
PYTHONPATH=. python -m models.train --device cuda --name agent_wm \
  --ckpt outputs/agent_wm/ckpt-last.pt
```

Useful flags: `--epochs`, `--batch_size`, `--lr`, `--folders headon crossing`, `--data_root /path/to/data`.

---

## 5. Visualize a checkpoint

```bash
PYTHONPATH=. python scripts/viz_eval.py \
  --ckpt outputs/agent_wm/ckpt-best.pt \
  --out outputs/viz
```

Writes:

- `outputs/viz/traj_gt_vs_pred.png` — history (gray), GT future (blue), prediction (red dashed); robot at origin
- `outputs/viz/corr_speed_agility_force_noise.png` — GT vs pred scatter + Pearson `r`
- `outputs/viz/tsne_latent.png` — t-SNE of `z`, colored by speed / agility / ‖F_robot‖ / noise
- `outputs/viz/corr_stats.txt`

If another job already owns GPU 0:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python scripts/viz_eval.py \
  --ckpt outputs/agent_wm/ckpt-best.pt --out outputs/viz
```

---

## 6. Test-set eval

```bash
PYTHONPATH=. python -m models.train --test_only \
  --ckpt outputs/agent_wm/ckpt-best.pt --device cuda --name agent_wm
```

Reports held-out ADE / FDE on the 10% test episode split (same seed).

---

## Reference run

On a single RTX 3090 (~25–30 s/epoch), seed 1:

| | val ADE | val FDE |
|---|---|---|
| epoch 1 | 0.42 | 0.80 |
| epoch 40 | 0.256 | 0.531 |
| epoch 49 | 0.248 | 0.517 |

Aux correlations at epoch 40 (`ckpt-best` at that point): speed `r=0.997`, agility `0.711`, robot force `0.815`, noise `0.728`.
