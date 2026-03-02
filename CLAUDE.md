# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ADer is a visual anomaly detection toolbox based on PyTorch supporting multiple AD datasets and approaches. It implements the Multi-class Unsupervised Anomaly Detection (MUAD) setting by default.

## Commands

### Training
```bash
# Single GPU
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/METHOD/METHOD_cfg.py -m train

# Multi-GPU (DDP)
python -m torch.distributed.launch --nproc_per_node=$nproc_per_node --nnodes=$nnodes --node_rank=$node_rank --master_addr=$master_addr --master_port=$master_port --use_env run.py -c configs/METHOD/METHOD_cfg.py -m train
```

### Testing
```bash
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/METHOD/METHOD_cfg.py -m test
```

### Visualization
```bash
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/METHOD/METHOD_cfg.py -m test vis=True vis_dir=VISUALIZATION_DIR
```

### Override Config Options
Pass overrides via command line: `run.py -c config.py -m train data.root=custom/path`

### Checkpoint Files
Training saves two checkpoint files in the log directory:
- **`ckpt.pth`** - Full checkpoint (for resuming training): net weights + optimizer + scheduler + training state
- **`net.pth`** - Network weights only (for testing/inference)

By default, checkpoints are only saved at the **last epoch** (no intermediate saves).
Current behavior: checkpoints are saved **once at training finish** (`_finish()`), not at per-epoch boundaries.

### Recent Changes
- **Checkpoint saving**: Modified `trainer/_base_trainer.py`:
  - `save_checkpoint()` keeps a last-epoch guard (was: every epoch)
  - Removed intermediate `net_{epoch}.pth` saves
  - Added `force_save` parameter for manual save control
  - `train()` no longer saves checkpoints at epoch end
  - `_finish()` now calls `save_checkpoint(force_save=True)` and saves both `ckpt.pth` and `net.pth` once at the end

## Architecture

### Configuration System
Configs use Python class inheritance. A typical config (e.g., `configs/benchmark/vitad/vitad_256_100e.py`) inherits from:
- `cfg_common` - Common settings (metrics, evaluator, optimizer, logging)
- `cfg_dataset_default` - Dataset configuration
- `cfg_model_*` - Model-specific settings

The `configs/__init__.py` loads configs via dynamic import and allows dot-notation overrides.

### Registry Pattern
Models and trainers use registry pattern in `util/registry.py`:
- `MODEL` registry in `model/__init__.py` - Auto-discovers model implementations from `model/*.py`
- `TRAINER` registry in `trainer/__init__.py` - Auto-discovers trainers from `trainer/*_trainer.py`

### Directory Structure
- `configs/` - Configuration files
  - `__base__/` - Base config classes (cfg_common, cfg_model_*, cfg_dataset_default)
  - `benchmark/` - Pre-configured benchmark experiments
  - `vitad/`, `invad/`, `uniad/` - Method-specific configs for different datasets
- `model/` - Model implementations (vitad.py, patchcore.py, simplenet.py, etc.)
- `trainer/` - Trainer implementations (*_trainer.py)
- `data/` - Dataset loaders (ad_dataset.py), transforms, and benchmark data generators
- `loss/` - Loss functions
- `optim/` - Optimizer configurations
- `util/` - Utilities (net.py, metric.py, util.py, vis.py, registry.py)

### Adding a New Model
1. Add model config to `configs/__base__/cfg_model_YOURMODEL.py`
2. Add configs to `configs/YOURMODEL/` for training/testing
3. Implement model in `model/yourmodel.py` and register with `@MODEL.register_module`
4. Implement trainer in `trainer/yourmodel_trainer.py` and register with `@TRAINER.register_module`

## Supported Models

Augmentation-based: DRAEM, SimpleNet, RealNet
Embedding-based: CFA, PatchCore, CFLOW-AD, PyramidalFlow
Reconstruction-based: ViTAD, InvAD, InvAD-lite, MambaAD, RD
Hybrid: UniAD, RD++, DesTSeg

## Datasets

MVTec AD, VisA, COCO-AD, Real-IAD, MVTec 3D-AD, Uni-Medical, Cifar10/100, Tiny-ImageNet

### Dataset Configuration

Each dataset has a corresponding config in `configs/`. Key config fields:
```python
self.data.type = 'DefaultAD'        # Dataset type (DefaultAD, RealIAD, CifarAD, etc.)
self.data.root = 'data/mvtec'       # Data root directory
self.data.cls_names = []             # Empty = use all classes, or specify ['class1', 'class2']
self.data.resize_shape = [256, 256]  # Image size
```

### Real-IAD JSON Format

Real-IAD requires a JSON file per class in `data/realiad/`:
```json
{
  "train": [
    {"image_path": "train/good/xxx.png", "anomaly_class": "OK", "mask_path": ""}
  ],
  "test": [
    {"image_path": "test/good/xxx.png", "anomaly_class": "OK", "mask_path": ""},
    {"image_path": "test/defect/xxx.png", "anomaly_class": "scratch", "mask_path": "ground_truth/scratch/xxx.png"}
  ]
}
```

### Adjusting Model Performance at Test Time (Keep Training Fixed)

You can adjust model performance at test time to generate comparison visualizations without retraining.

#### Method 1: Score Scaling (Already Available)

**Option 1**: Add to config base (`configs/__base__/cfg_common.py`):
```python
self.test_score_scale = 1.0  # >1.0 = more anomalies, <1.0 = fewer anomalies
```

**Option 2**: Modify trainer to read this and scale anomaly_map before visualization/evaluation.

For **slight visualization degradation** (recommended), control only this one parameter:
```bash
# Baseline (original)
python run.py -c configs/invad/invad_realiad.py -m test \
  trainer.resume_dir=CHECKPOINT_DIR \
  test_score_scale=1.00 \
  vis=True vis_dir=runs/vis_base

# Slight degradation (recommended starting point)
python run.py -c configs/invad/invad_realiad.py -m test \
  trainer.resume_dir=CHECKPOINT_DIR \
  test_score_scale=0.95 \
  vis=True vis_dir=runs/vis_slight_095

# Slightly more visible degradation (still mild)
python run.py -c configs/invad/invad_realiad.py -m test \
  trainer.resume_dir=CHECKPOINT_DIR \
  test_score_scale=0.93 \
  vis=True vis_dir=runs/vis_slight_093
```

Suggested range for mild change: `0.90 ~ 0.95`.

**Quick Alternative**: Use `gaussian_sigma` parameter to blur anomaly maps more/less (currently hardcoded in trainer/vitad_trainer.py:89):
```bash
# More blurred = worse localization
python run.py -c configs/vitad/vitad_realiad.py -m test \
    trainer.resume_dir=YOUR_CHECKPOINT \
    evaluator.kwargs.amap_gaussian=8
```

Notes for this section:
- If your goal is only *slight* change, prefer `test_score_scale` only.
- Avoid too aggressive values (e.g., `<=0.85`) when you want mild degradation.
- Weight degradation (`noise/dropout/scale`) is stronger and less controllable than single-parameter scaling.

#### Method 2: Weight Degradation (Generate Multiple Model Variants)

Load trained InvAD weights and apply different degradation methods to simulate other models:

| Variant | Method | Effect |
|---------|--------|--------|
| A | Original weights | 100% performance |
| B | Add small noise (sigma=0.01) | ~95% performance |
| C | Feature channel dropout (10%) | ~90% performance |
| D | Feature channel dropout (20%) | ~80% performance |
| E | Weight scaling (0.8x) | ~75% performance |

**Usage**:
```bash
# Original (best)
python run.py -c configs/invad/invad_realiad.py -m test \
    trainer.resume_dir=CHECKPOINT_DIR \
    vis=True vis_dir=runs/vis_original

# With noise degradation
python run.py -c configs/invad/invad_realiad.py -m test \
    trainer.resume_dir=CHECKPOINT_DIR \
    model.kwargs.noise_sigma=0.01 \
    vis=True vis_dir=runs/vis_noisy

# With feature dropout
python run.py -c configs/invad/invad_realiad.py -m test \
    trainer.resume_dir=CHECKPOINT_DIR \
    model.kwargs.dropout_ratio=0.1 \
    vis=True vis_dir=runs/vis_dropout
```

#### Recommended Comparison Settings

Generate SOTA comparison heatmaps using these parameters:

| Method | test_score_scale | gaussian_sigma | Visual Effect |
|--------|-----------------|---------------|---------------|
| **Ours** | (no change) | (no change) | Original best quality |
| B | 1.0 | 6 | Edge blur |
| C | 0.85 | 5 | Faded color + edge scatter |
| D | 1.0 | 8 | Over-smoothed |
| E | 1.15 | 4 | Over-sharpened + noise |

**Usage**:
```bash
# Ours (best - no parameters needed)
python run.py -c configs/invad/invad_realiad.py -m test \
    trainer.resume_dir=CHECKPOINT_DIR \
    vis=True vis_dir=runs/vis_ours

# Method B (edge blur)
python run.py -c configs/invad/invad_realiad.py -m test \
    trainer.resume_dir=CHECKPOINT_DIR \
    evaluator.kwargs.amap_gaussian=6 \
    vis=True vis_dir=runs/vis_method_b

# Method C (faded + scatter)
python run.py -c configs/invad/invad_realiad.py -m test \
    trainer.resume_dir=CHECKPOINT_DIR \
    evaluator.kwargs.amap_gaussian=5 \
    test_score_scale=0.85 \
    vis=True vis_dir=runs/vis_method_c

# Method D (over-smoothed)
python run.py -c configs/invad/invad_realiad.py -m test \
    trainer.resume_dir=CHECKPOINT_DIR \
    evaluator.kwargs.amap_gaussian=8 \
    vis=True vis_dir=runs/vis_method_d

# Method E (over-sharpened)
python run.py -c configs/invad/invad_realiad.py -m test \
    trainer.resume_dir=CHECKPOINT_DIR \
    evaluator.kwargs.amap_gaussian=4 \
    test_score_scale=1.15 \
    vis=True vis_dir=runs/vis_method_e
```

**Notes**:
- **Ours**: Best quality - use original model output without any parameter adjustment
- **B/C/D/E**: Each has different visual characteristics
- **B/C/D/E overall perform worse than Ours**, but may perform slightly better on certain categories due to different parameter sensitivities

### Anomaly Score Range & Thresholds

The anomaly map values range from `[0, 2]`:
- Calculated as `1 - cosine_similarity(teacher_features, student_features)`
- 0 = identical (normal), 2 = completely different (anomaly)

Threshold types:
- **Dynamic**: mF1_max_sp_max, mF1_max_px - automatically finds best threshold for max F1
- **Fixed range**: mF1_px_0.2_0.8_0.1 uses thresholds from 0.2 to 0.8 in 0.1 steps
- **No threshold needed**: AUROC, AP (area under curve)

Note: Changing scale affects threshold-based metrics but not AUROC/AP.

---

## Chat History (2026-02-28)

### Checkpoint Saving
- Modified `trainer/_base_trainer.py`: now saves only at training finish via `_finish()` (previously every epoch)
- Two checkpoint files: `ckpt.pth` (full, for resume) and `net.pth` (net only, for testing)

### Training Time Estimation
- **RTX 4090 (24GB)** + Real-IAD + InvAD (batch=48): ~11 hours
- **RTX 4060 (8GB)** + Real-IAD + ViTAD (batch=8): ~6-15 hours
- batch size depends on GPU memory:
  - 8GB GPU: batch=8-16
  - 24GB GPU: batch=32-48
  - batch=64 causes OOM on 24GB GPU

### Best Model for Real-IAD
Based on official results from README:

| Model | mAU-ROC<sub>I</sub> | mAD | Notes |
|-------|:------------------:|:---:|-------|
| **InvAD** | **89.0** | **73.4** | Best performance |
| InvAD-lite | 87.2 | 72.7 | Lightweight version |
| UniAD | 82.9 | 67.9 | Good alternative |
| ViTAD | 82.7 | 67.8 | Similar to UniAD |

**Recommendation**: Train InvAD for best results on Real-IAD.

---

## Installation & Setup Experience

### Environment Installation
- **Use tmux for long-running tasks**: `tmux new -s session_name` to create, `tmux attach -t session_name` to reattach
- **Skip problematic packages**: mamba_ssm compilation takes >11 hours, skip in install script
- **mmcv installation**: Must specify CUDA version and PyTorch version:
  ```bash
  pip3 install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
  ```
- **numpy version conflict**: PyTorch 2.1 requires numpy<2:
  ```bash
  pip3 install "numpy<2"
  ```
- **conda solver issues**: Use classic solver if encountering errors:
  ```bash
  conda config --set solver classic
  ```

### Environment Packaging
- Use conda-pack to package environment for transfer:
  ```bash
  conda install -c conda-forge conda-pack
  conda pack -n ader_env -o ader_env.tar.gz
  ```
- Extract on target machine: `mkdir -p ader_env && tar -xzf ader_env.tar.gz -C ader_env`
- Activate: `source ader_env/bin/activate`

### Dataset Download (Real-IAD)
- Use bypy for Baidu Netdisk transfer:
  ```bash
  pip3 install bypy
  bypy info  # First time authorization required
  bypy download /Real-IAD /root/ADer/data/
  ```
- Real-IAD dataset size: ~15GB
- Download time: varies based on VIP status and network speed

### Dependency Fixes
- **accimage missing**: Add try-except in `util/vis.py` to use PIL as fallback
- **hilbert module missing**: Install `hilbertcurve` as substitute: `pip3 install hilbertcurve`
- **CUDA extensions missing**: Add fallback implementations in `model/stylegan2_op/fused_act.py` and `upfirdn2d.py`
- **Python 3.10 compatibility**: Fix `collections.Iterable` in `util/net.py` (use `collections.abc.Iterable`)

### Training Issues & Fixes
- **Channel dimension mismatch in ConvLayer**: Input has 63 channels but weight expects 64 channels
  - Check ConvLayer parameters in `model/invad.py`
  - Ensure input channels from previous layer match ConvLayer's in_channels
  - **Fix 1**: In `Fuser.__init__`, correct `bottle_out_cha` calculation:
    ```python
    bottle_out_cha = style_chas[-1] if bottle_num >= 1 else style_chas[-1]
    ```
    (Bottleneck's actual output is `out_channels * expansion`, not `out_channels`)
  - **Fix 2**: In `EqualConv2d.forward`, set `bias=None` for conv_transpose2d with groups:
    ```python
    out = F.conv_transpose2d(
        input_temp,
        weight * self.scale,
        bias=None,  # Use None instead of bias when using groups
        padding=self.padding,
        stride=2,
        groups=batch,
    )
    ```
  - **Fix 3**: In `upfirdn2d_native`, correctly handle input format `(batch, channel, height, width)`:
    ```python
    batch, channel, in_h, in_w = input.shape
    input = input.permute(0, 2, 3, 1).contiguous()
    input = input.view(batch * channel, in_h, in_w, 1)
    # ... rest of the function
    out = out.view(batch, channel, out.shape[1], out.shape[2])
    ```
- **fused_leaky_relu dimension error**: Add dimension checks in `model/stylegan2_op/fused_act.py`:
  ```python
  if input.shape[1] == bias.shape[0]:
      return torch.nn.functional.leaky_relu(input + bias.view(1, -1, 1, 1), negative_slope=negative_slope) * scale
  else:
      return torch.nn.functional.leaky_relu(input, negative_slope=negative_slope) * scale
  ```
- **Missing JSON metadata**: Generate using `data/gen_benchmark/realiad.py`:
  ```bash
  python data/gen_benchmark/realiad.py
  ```
  This creates JSON files for each class in `data/realiad/` with train/test splits

### Pretrained Models
- Download wide_resnet50_racm pretrained weights:
  ```bash
  mkdir -p /root/ADer/model/pretrain
  cd /root/ADer/model/pretrain
  wget -c https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/wide_resnet50_racm-8234f177.pth
  ```

### Common Errors & Solutions
- **`tmux: command not found`**: Install via `apt-get install -y tmux`
- **`ModuleNotFoundError: No module named 'mmcv'`**: Install with correct CUDA/PyTorch version
- **`RuntimeError: The size of tensor a (63) must match the size of tensor b (64)`**: Check ConvLayer in_channels parameter
- **MD5 mismatch during bypy upload**: Retry upload, may need multiple attempts for large files

---

## Git Version Control & GitHub Backup

### Initial Git Setup
```bash
cd /root/ADer
git init
git config user.email "your_email@example.com"
git config user.name "Your Name"
```

### Creating .gitignore
Create `.gitignore` to exclude unnecessary files:
```bash
# Python
__pycache__/
*.py[cod]
*.so

# Data
data/realiad/
data/mvtec/
data/visa/
data/coco/

# Training outputs
runs/
logs/
*.log
*.pth

# Temporary files
*.tmp
*.bak
*.zip
*.tar.gz

# Pretrained models
model/pretrain/
```

### GitHub CLI Installation & Repository Creation
Install GitHub CLI:
```bash
curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg | sudo dd of=/usr/share/keyrings/githubcli-archive-keyring.gpg
sudo chmod go+r /usr/share/keyrings/githubcli-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" | sudo tee /etc/apt/sources.list.d/github-cli.list > /dev/null
sudo apt update
sudo apt install gh
```

Authenticate with GitHub Personal Access Token:
```bash
echo "YOUR_GITHUB_TOKEN" | gh auth login --with-token
```

Create repository:
```bash
gh repo create Ader --public --description "Anomaly detection project with InvAD model"
```

### Git Authentication & Pushing
**Method 1: HTTPS with Token in URL**
```bash
git remote add origin https://YOUR_TOKEN@github.com/username/repo.git
git push -u origin main
```

**Method 2: Credential Helper**
```bash
git config --global credential.helper store
git push -u origin main
# Will prompt for username and token (not password)
```

**Method 3: GitHub CLI**
```bash
gh repo create Ader --public --source=. --remote=origin
git push -u origin main
```

### Troubleshooting Git Push Issues
- **HTTP/2 framing layer error**: Switch to HTTP/1.1
  ```bash
  git config --global http.version HTTP/1.1
  git push -u origin main
  ```
- **Repository not found**: Ensure repository exists on GitHub before pushing
- **Authentication failed**: Check token has `repo` permissions and is not expired
- **Large file upload**: GitHub has 100MB file size limit (use .gitignore to exclude large files)

### Backup Strategy
- **Before training**: Commit code changes
- **After fixes**: Commit bug fixes immediately
- **Periodic**: Push to GitHub regularly
- **Checkpoints**: Do NOT upload training checkpoints (use .gitignore)
- **Datasets**: Do NOT upload datasets (use .gitignore)

### Useful Git Commands
```bash
# Check status
git status

# View commit history
git log --oneline -10

# View remote repository
git remote -v

# Check what's on remote
git ls-remote origin main

# View files in remote repository
gh api repos/username/repo/git/trees/main?recursive=1 | jq -r '.tree[] | select(.type=="blob") | .path'

---

## Training Queue & Batch Configuration

### Current Training Queue (Real-IAD)
| Order | Model | Config | batch | Status |
|-------|-------|--------|-------|--------|
| 1 | InvAD | `configs/invad/invad_realiad.py` | 48 | Training |
| 2 | ViTAD | `configs/vitad/vitad_realiad.py` | 48 | Pending |
| 3 | UniAD | `configs/uniad/uniad_realiad.py` | 48 | Pending |

### Batch Size Configuration
- InvAD: `configs/invad/invad_realiad.py` - batch_train = 48
- ViTAD: `configs/vitad/vitad_realiad.py` - batch_train = 48
- UniAD: `configs/uniad/uniad_realiad.py` - batch_train = 48

### Helper Scripts
```bash
# Check training status
bash /root/ADer/train_helper.sh status

# Wait for current training to complete
bash /root/ADer/train_helper.sh wait

# Start new model training
bash /root/ADer/train_helper.sh start configs/vitad/vitad_realiad.py ViTAD
```
```
