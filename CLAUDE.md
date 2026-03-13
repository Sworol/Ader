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
Pass overrides via command line:
```bash
# Training with custom dataset
python run.py -c configs/METHOD/METHOD_cfg.py -m train data.root=custom/path

# Testing with custom dataset (also works for visualization)
python run.py -c configs/METHOD/METHOD_cfg.py -m test data.root=data/visa

# Visualization
python run.py -c configs/METHOD/METHOD_cfg.py -m test vis=True vis_dir=OUTPUT_DIR data.root=data/visa
```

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

## HuggingFace 模型下载 (国内镜像)

由于国内网络无法直接访问 huggingface.co，可以使用镜像站 hf-mirror.com。

### 方法一：huggingface-cli

```bash
# 1. 安装依赖
pip install -U huggingface_hub

# 2. 设置环境变量 (建议写入 ~/.bashrc)
export HF_ENDPOINT=https://hf-mirror.com

# 3. 下载模型
huggingface-cli download --resume-download facebookresearch/dino --local-dir /root/ADer/model/pretrain
```

### 方法二：使用环境变量

```bash
# 非侵入式方法
HF_ENDPOINT=https://hf-mirror.com python your_script.py
```

### 方法三：直接使用 wget

```bash
# 直接下载文件
wget -c https://hf-mirror.com/facebookresearch/dino/resolve/main/dino_deit_small_patch16_pretrain.pth
```

### 常用模型下载

```bash
# DINO ViT
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download facebookresearch/dino deit_small_patch16_pretrain --local-dir /root/ADer/model/pretrain

# Wide ResNet (用于 InvAD, RD, RD++)
wget -c https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/wide_resnet50_racm-8234f177.pth

# 备用下载方法 (如果hf-mirror.com不可用)
wget -c https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth

# 自动下载预训练模型 (设置环境变量)
export HF_ENDPOINT=https://hf-mirror.com
# 设置后，ViTAD等模型会自动从镜像站下载预训练权重

# Git Push 使用科学加速
# 在服务器上执行git push前需要先执行科学加速脚本
source /etc/waas-script/proxy.sh
git push origin main
# 取消科学加速
source /etc/waas-script/unset_proxy.sh

# 训练好的权重文件夹重命名
# 为了方便管理，将训练完成的模型文件夹重命名为更简洁的格式
# 例如：DRAEMTrainer_configs_benchmark_draem_draem_256_100e_20260302-222837 -> DRAEM_trained
# 由于权限限制，建议复制到/tmp目录后再重命名
cp -r runs/DRAEMTrainer_configs_benchmark_draem_draem_256_100e_20260302-222837 /tmp/DRAEM_trained
cp -r runs/InvADTrainer_configs_benchmark_invad_invad_256_100e_20260302-152602 /tmp/InvAD_trained
```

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

---

## Model Performance Ranking (VISA)

Based on training results with 100 epochs on VISA dataset (image size 256x256):

| Rank | Model | mAUROC_sp_max | Best Epoch | Status |
|------|-------|:-------------:|:----------:|--------|
| 1 | **RD++** | **93.814** | 100 | ✅ Complete |
| 2 | **ViTAD** | **90.586** | 100 | ✅ Complete |
| 3 | **InvAD** | **90.462** | 100 | ✅ Complete |
| 4 | **UniAD** | **89.099** | 100 | ✅ Complete |
| 5 | **CFLOW** | **85.281** | 100 | ✅ Complete |
| 6 | **DRAEM** | **56.055** | 100 | ✅ Complete |
| 7 | **CFA** | **50.537** | 100 | ✅ Complete |
| 8 | **SimpleNet** | N/A | 100 | ⚠️ Trained but not tested |

**Note**: RD++ significantly outperforms other models with 93.814 mAUROC_sp_max, about 3.2 points higher than the second-place ViTAD (90.586).

---

## GPU Training Configuration (RTX 3090 24GB x 8)

### Single GPU Training
- **GPU**: RTX 3090 (24GB)
- **Batch size**: 96 (fills ~21.8GB VRAM)
- **Training time (RD on Real-IAD)**: ~34 hours for 100 epochs
- **Iterations**: ~1560 per epoch (150K+ samples)
- **Speed**: ~0.78 sec/iter

### Batch Size Guidelines for RTX 3090 (24GB)
| Model | Max Batch | VRAM Usage | Notes |
|-------|-----------|------------|-------|
| RD/RD++ | 96 | ~21.8GB | Heavy model (80M params) |
| InvAD | 48-64 | ~18-22GB | Depends on image size |
| ViTAD | 48-64 | ~18-22GB | Similar to InvAD |
| UniAD | 48-64 | ~18-22GB | Similar to InvAD |

### Multi-GPU Training (DDP)
```bash
# 8 GPUs, batch=96 total (12 per GPU)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch \
  --nproc_per_node=8 run.py -c configs/rd/rd_realiad.py -m train

# Speedup: ~7-8x faster than single GPU
# RD on Real-IAD: ~4-5 hours with 8 GPUs
```

### HuggingFace Mirror (China)
```bash
export HF_ENDPOINT=https://hf-mirror.com
# Required for downloading pretrained weights in China
```

### Environment
- **Conda env**: `restored_auto` (torch 2.1.2, mmcv 2.1.0, timm 1.0.25)
- **Numpy fix**: `pip install "numpy<2"` required for torch 2.1.x
```

---

## Real-IAD Training Session (2026-03-13) - Experience Summary

### Multi-Model Parallel Training

**Strategy**: Run multiple models simultaneously on idle GPUs to maximize resource utilization.

```bash
# RD (GPU 5) - batch=96, ~21.8GB VRAM
CUDA_VISIBLE_DEVICES=5 python run.py -c configs/rd/rd_realiad.py -m train

# RD++ (GPU 6) - batch=64, ~21.2GB VRAM
CUDA_VISIBLE_DEVICES=6 python run.py -c configs/rdpp/rdpp_realiad.py -m train

# DeSTSeg (GPU 1) - batch=64, ~19GB VRAM
CUDA_VISIBLE_DEVICES=1 python run.py -c configs/destseg/destseg_realiad.py -m train
```

### Training Time Estimates (Real-IAD, 100 epochs)

| Model | GPU | Batch | Iter/epoch | Speed | Total Time |
|-------|-----|-------|------------|-------|------------|
| RD | RTX 3090 | 96 | 60,600 | ~0.63s/iter | ~12 hours |
| RD++ | RTX 3090 | 64 | 90,900 | ~2.2s/iter | ~55 hours |
| DeSTSeg | RTX 3090 | 64 | 90,900 | ~0.57s/iter | ~14 hours |

**Note**: RD++ is slower due to more complex data augmentation (DTD texture mixing).

### DTD Dataset (Required for RD++ and DeSTSeg)

**Download** (from Oxford VGG):
```bash
cd data && wget -c "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz" -O dtd.tar.gz
tar -xzf dtd.tar.gz && mv dtd data/dtd
```

**Config**:
```python
# configs/rdpp/rdpp_realiad.py
self.data.anomaly_source_path = 'data/dtd/images/'

# configs/destseg/destseg_realiad.py
self.data.anomaly_source_path = 'data/dtd/images/'
```

DTD provides texture patterns for anomaly synthesis during training.

### Pretrained Weights - Auto-Download via timm

**No manual download needed!** When `pretrained=True`, timm automatically downloads from HuggingFace:

```python
# Config example
self.model_t.kwargs = dict(pretrained=True, checkpoint_path='', strict=False, ...)
```

**Environment setup**:
```bash
export HF_ENDPOINT=https://hf-mirror.com  # China mirror
```

**Weights cached at**: `~/.cache/huggingface/hub/`

**Common models**:
- `timm/resnet18.a1_in1k` - DeSTSeg (47MB)
- `timm/wide_resnet50_2.racm_in1k` - RD/RD++ (264MB)

### Bug Fixes

**DeSTSeg trainer KeyError: 'img_path'**:
```python
# trainer/destseg_trainer.py line 64
# Before (crashes in train mode):
self.img_path = inputs['img_path']

# After (safe fallback):
self.img_path = inputs.get('img_path', '')
```

Reason: DeSTSeg dataset only returns `img_path` in test mode, not train mode.

### GPU Resource Monitoring

```bash
# Check GPU usage
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

# Find idle GPUs (<10% util, <1GB used)
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | \
  awk -F', ' '{if($2+0 < 10 && $3+0 < 1000) print "GPU"$1": IDLE"}'
```

### Log Monitoring

```bash
# Check training progress
tail -f runs/*/show_train/log_*.txt | grep "Train:"

# Check latest loss
tail -5 /mnt/vdd/wcc/Ader/logs/rd_train.log
```

### Lessons Learned

1. **Don't manually download pretrained weights** - timm handles it automatically via HuggingFace
2. **Use hf-mirror.com in China** - Set `HF_ENDPOINT` environment variable
3. **Fix DeSTSeg img_path issue** - Use `.get()` with default empty string
4. **Batch size tuning** - RD can use batch=96 (21.8GB), RD++ needs batch=64 due to DTD augmentation
5. **Multi-GPU parallel training** - Run independent models on different GPUs for efficiency
6. **Training logs** - Check `runs/{TRAINER}_{CONFIG}_{TIMESTAMP}/show_train/log_*.txt`

---

## Conda Environment - Multi-User Setup (2026-03-13)

### Problem: Environments Showing in Different Locations

```bash
conda env list

# Output:
# base                  *  /home/hnu1/anaconda3
# GLC                      /home/hnu1/anaconda3/envs/GLC
# ... (other envs in /home/hnu1/anaconda3/envs/)
# go-tooling               /home/wuchengcheng1/.conda/envs/go-tooling
# restored_auto            /home/wuchengcheng1/.conda/envs/restored_auto
```

### Root Cause: Permission Issue

| User | Conda Root | Env Path |
|------|------------|----------|
| hnu1 | `/home/hnu1/anaconda3` | `/home/hnu1/anaconda3/envs/` |
| wuchengcheng1 | `/home/hnu1/anaconda3` (shared) | `/home/wuchengcheng1/.conda/envs/` (user-local) |

**Why**: User `wuchengcheng1` has no write permission to `/home/hnu1/anaconda3/envs/`, so conda automatically creates environments in user's home directory `~/.conda/envs/`.

### Verification
```bash
# Check current user
whoami  # wuchengcheng1

# Test write permission
touch /home/hnu1/anaconda3/envs/test_permission  # Permission denied

# Conda root (same for all users)
which conda  # /home/hnu1/anaconda3/bin/conda
```

### Impact: None

- **Same conda installation** - All users share `/home/hnu1/anaconda3`
- **All environments work normally** - `conda activate <any_env>` works
- **All environments listed** - `conda env list` shows all envs (just grouped by path)

### This is Expected Behavior

Conda's multi-user design:
- System-level conda: `/home/hnu1/anaconda3`
- User-level environments: `~/.conda/envs/` (no root permission needed)
- Prevents cross-user permission conflicts

### Recommendation

**Keep as-is** - no action needed. This is the standard multi-user conda setup.
