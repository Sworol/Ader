# AGENTS.md - Hands-Off 指南

> **目录变更提醒（2026-03-26）**
>
> - 代码主目录已迁移到 `/home/ufile/group_3/zjx/Ader`，请在该路径下执行所有命令。
> - `data/` 仍指向 `/home/datasets/zjx/Ader/data`（符号链接），避免重复拷贝 TB 级数据。
> - `runs/` 已落盘到 `/home/ufile/group_3/zjx/Ader/runs`（真实目录，空间更充足），新的 checkpoint、可视化等都会直接写入该路径。
> - 如需扩容或备份，数据部分查看 `/home/datasets/zjx/Ader/data`，训练产物查看 `/home/ufile/group_3/zjx/Ader/runs`。

## 快速续接提示

在 `/home/ufile/group_3/zjx/Ader` 打开 Codex 终端后，可直接输入这一句来让助手恢复当前流水线：

```
继续执行既定流水线：按照既定顺序逐个模型（每个4卡DDP）训练，训练末尾跳过评估 `trainer.skip_eval=True`，并在相同抽样样本上生成可视化，conda 环境 `ader`。
```

## train_supervisor.py 一键顺序训练

脚本路径：`/home/ufile/group_3/zjx/Ader/train_supervisor.py`

- 功能：读取脚本内 `TASKS` 队列（mambaad → simplenet → realnet → rdpp → invad），逐个模型用 4 卡 DDP 训练，并自动带上 `trainer.skip_eval=True`。每次训练完成后立即触发固定 10 张 NG 抽样的可视化（`vis=True data.ng_only=True data.max_ng_per_cls=10`），输出统一放在 `/home/ufile/group_3/zjx/Ader/runs`。
- 日志：训练写入 `logs/train_<key>.log`，可视化写入 `logs/vis_<key>.log`，可随时 `tail -f` 跟进。

### 常用命令

```bash
conda activate ader
cd /home/ufile/group_3/zjx/Ader
python train_supervisor.py --gpus 0,1,2,3
```

可选参数：
- `--start <key>`：从指定任务开始；`key` 取值见脚本 `TASKS`。
- `--only key1 key2 ...`：仅运行给定子集，顺序按 `TASKS` 保持不变。
- `--gpus 0,1,2,3`：覆盖 `CUDA_VISIBLE_DEVICES`（默认 0-3）；配合 `--nproc`（默认 4）控制 DDP 进程数。
- `--skip-vis`：只训练，不执行可视化。
- `--dry-run`：只打印计划命令，便于确认。
- `--wait-session name` + `--poll-seconds 60`：若其它 tmux session 尚在跑，先等待其结束再启动流水线。

示例：只重跑 `rdpp` 与 `invad`，跳过可视化

```bash
python train_supervisor.py --start rdpp --only rdpp invad --skip-vis
```

本文档提供 **零代码修改** 的自动化方案，让你可以像使用智能助手一样指挥系统完成任务。

## 前置说明

所有操作基于现有代码的**参数化配置**，无需修改任何源代码。核心思路：

- **Config 覆盖**: 通过命令行覆盖配置参数
- **CLI 参数**: 使用命令行参数控制行为
- **环境变量**: 通过环境变量调整运行时配置

---

## 快速命令模板

### 1. 抽样测试 (每个类固定数量的 NG 样本)

**场景**: 快速验证模型效果,避免全量测试卡住

```bash
# ViTAD - 每个类 10 张 NG
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m test \
  data.ng_only=True data.max_ng_per_cls=10

# InvAD - 每个类 10 张 NG
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/invad/invad_realiad.py -m test \
  data.ng_only=True data.max_ng_per_cls=10

# RD - 每个类 10 张 NG
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad.py -m test \
  data.ng_only=True data.max_ng_per_cls=10

# UniAD - 每个类 10 张 NG
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/uniad/uniad_realiad.py -m test \
  data.ng_only=True data.max_ng_per_cls=10
```

**自定义采样数量**:
```bash
# 每个类 20 张
data.max_ng_per_cls=20

# 每个类 5 张
data.max_ng_per_cls=5
```

---

### 2. 可视化 (固定前 N 个 NG 样本)

**场景**: 生成对比实验的可视化结果

```bash
# ViTAD 可视化
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m test \
  vis=True vis_dir=runs/vis_vitad_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10

# InvAD 可视化
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/invad/invad_realiad.py -m test \
  vis=True vis_dir=runs/vis_invad_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10

# RD 可视化
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad.py -m test \
  vis=True vis_dir=runs/vis_rd_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10

# UniAD 可视化
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/uniad/uniad_realiad.py -m test \
  vis=True vis_dir=runs/vis_uniad_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10
```

**输出说明**:
- 每个类生成 10 张 NG 样本的可视化
- 输出文件: `*_img.png` (原图), `*_mask.png` (真值掩码), `*_amp.png` (异常热力图)
- 目录结构: `runs/vis_{model}_realiad_ng10/{model}/realiad/{class}/NG/...`

---

### 3. 特定类别测试

**场景**: 只测试感兴趣的特定类别

```bash
# 只测试 audiojack 类 (10 张 NG)
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad.py -m test \
  data.cls_names=['audiojack'] data.ng_only=True data.max_ng_per_cls=10

# 只测试 usb_cable 和 battery 类
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad.py -m test \
  data.cls_names=['usb_cable','battery'] data.ng_only=True data.max_ng_per_cls=10
```

---

### 4. 后台训练 (推荐)

**场景**: 长时间训练任务,防止会话中断导致训练终止

```bash
# ViTAD Real-IAD
nohup bash -c 'source ~/.conda/envs/restored_auto/bin/activate && CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m train' > logs/vitad_realiad.log 2>&1 &

# InvAD Real-IAD
nohup bash -c 'source ~/.conda/envs/restored_auto/bin/activate && CUDA_VISIBLE_DEVICES=1 python run.py -c configs/invad/invad_realiad.py -m train' > logs/invad_realiad.log 2>&1 &

# RD Real-IAD
nohup bash -c 'source ~/.conda/envs/restored_auto/bin/activate && CUDA_VISIBLE_DEVICES=2 python run.py -c configs/rd/rd_realiad.py -m train' > logs/rd_realiad.log 2>&1 &

# UniAD Real-IAD
nohup bash -c 'source ~/.conda/envs/restored_auto/bin/activate && CUDA_VISIBLE_DEVICES=3 python run.py -c configs/uniad/uniad_realiad.py -m train' > logs/uniad_realiad.log 2>&1 &
```

**监控训练进度**:
```bash
# 查看日志
tail -f logs/vitad_realiad.log

# 查看最近训练进度
grep "Train:" logs/vitad_realiad.log | tail -5

# 查看 GPU 使用情况
nvidia-smi
```

---

### 5. 断点续训

**场景**: 训练中断后从中断位置继续

```bash
# 从 runs/ViTADTrainer_... 目录续训
nohup bash -c 'source ~/.conda/envs/restored_auto/bin/activate && CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m train trainer.resume_dir=runs/ViTADTrainer_configs_vitad_vitad_realiad_20260326-103342' > logs/vitad_restart.log 2>&1 &
```

---

### 6. 模型测试 (完整评估)

**场景**: 完整评估模型在所有类别上的性能

```bash
# ViTAD 完整测试
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m test

# InvAD 完整测试
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/invad/invad_realiad.py -m test

# RD 完整测试
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad.py -m test

# UniAD 完整测试
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/uniad/uniad_realiad.py -m test
```

---

### 7. 一键可视化 (所有模型)

**场景**: 批量生成所有已训练模型的可视化

```bash
# ViTAD
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m test \
  vis=True vis_dir=runs/vis_vitad_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10

# 等待完成后再执行下一个
# InvAD
CUDA_VISIBLE_DEVICES=1 python run.py -c configs/invad/invad_realiad.py -m test \
  vis=True vis_dir=runs/vis_invad_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10

# RD
CUDA_VISIBLE_DEVICES=2 python run.py -c configs/rd/rd_realiad.py -m test \
  vis=True vis_dir=runs/vis_rd_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10

# UniAD
CUDA_VISIBLE_DEVICES=3 python run.py -c configs/uniad/uniad_realiad.py -m test \
  vis=True vis_dir=runs/vis_uniad_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10
```

**并行执行 (不同 GPU)**:
```bash
# ViTAD (GPU 0)
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m test vis=True vis_dir=runs/vis_vitad_realiad_ng10 data.ng_only=True data.max_ng_per_cls=10 &

# InvAD (GPU 1)
CUDA_VISIBLE_DEVICES=1 python run.py -c configs/invad/invad_realiad.py -m test vis=True vis_dir=runs/vis_invad_realiad_ng10 data.ng_only=True data.max_ng_per_cls=10 &

# RD (GPU 2)
CUDA_VISIBLE_DEVICES=2 python run.py -c configs/rd/rd_realiad.py -m test vis=True vis_dir=runs/vis_rd_realiad_ng10 data.ng_only=True data.max_ng_per_cls=10 &

# UniAD (GPU 3)
CUDA_VISIBLE_DEVICES=3 python run.py -c configs/uniad/uniad_realiad.py -m test vis=True vis_dir=runs/vis_uniad_realiad_ng10 data.ng_only=True data.max_ng_per_cls=10 &
```

---

## 参数说明

### 数据过滤参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `data.ng_only=True` | 只测试异常(NG)样本 | `data.ng_only=True` |
| `data.max_ng_per_cls=N` | 每个类最多 N 张 NG 样本 | `data.max_ng_per_cls=10` |
| `data.cls_names=['cls1','cls2']` | 只测试指定类别 | `data.cls_names=['audiojack']` |
| `data.root=path` | 指定数据集路径 | `data.root=data/visa` |

### 可视化参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `vis=True` | 开启可视化 | `vis=True` |
| `vis_dir=DIR` | 指定输出目录 | `vis_dir=runs/vis_rd_realiad_ng10` |
| `skip_eval=True` | 跳过评估 (仅可视化) | `skip_eval=True` |

### 训练参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `trainer.resume_dir=PATH` | 从中断处继续训练 | `trainer.resume_dir=runs/RDTrainer_...` |
| `data.batch_size=N` | 调整 batch size | `data.batch_size=48` |
| `trainer.epoch_full=N` | 调整训练轮数 | `trainer.epoch_full=50` |

---

## 常见场景

### 场景 1: 快速验证模型权重

```bash
# 检查权重是否存在
ls runs/Real-IAD-weights/vitad/net.pth

# 抽样测试 (每个类 5 张)
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m test \
  data.ng_only=True data.max_ng_per_cls=5
```

### 场景 2: 生成论文用可视化对比图

```bash
# 生成所有模型的可视化 (每个类 10 张)
# ViTAD
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m test \
  vis=True vis_dir=runs/vis_vitad_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10

# InvAD
CUDA_VISIBLE_DEVICES=1 python run.py -c configs/invad/invad_realiad.py -m test \
  vis=True vis_dir=runs/vis_invad_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10

# RD
CUDA_VISIBLE_DEVICES=2 python run.py -c configs/rd/rd_realiad.py -m test \
  vis=True vis_dir=runs/vis_rd_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10

# UniAD
CUDA_VISIBLE_DEVICES=3 python run.py -c configs/uniad/uniad_realiad.py -m test \
  vis=True vis_dir=runs/vis_uniad_realiad_ng10 \
  data.ng_only=True data.max_ng_per_cls=10
```

### 场景 3: 训练新模型

```bash
# 后台训练 (使用空闲 GPU)
nohup bash -c 'source ~/.conda/envs/restored_auto/bin/activate && CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m train' > logs/vitad_realiad.log 2>&1 &

# 查看进度
tail -f logs/vitad_realiad.log

# 检查 GPU 使用
nvidia-smi
```

### 场景 4: 测试特定类别

```bash
# 只测试 audiojack 类的前 10 张 NG
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad.py -m test \
  data.cls_names=['audiojack'] data.ng_only=True data.max_ng_per_cls=10
```

### 场景 5: 比较不同采样数量

```bash
# 5 张 NG 每类
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad.py -m test \
  data.ng_only=True data.max_ng_per_cls=5

# 10 张 NG 每类
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad.py -m test \
  data.ng_only=True data.max_ng_per_cls=10

# 20 张 NG 每类
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad.py -m test \
  data.ng_only=True data.max_ng_per_cls=20
```

---

## 输出目录结构

### 可视化输出

```
runs/vis_{model}_realiad_ng10/
└── {model}/
    └── realiad/
        └── {class}/
            └── NG/
                ├── *_img.png    # 原图
                ├── *_mask.png   # 真值掩码
                └── *_amp.png    # 异常热力图
```

### 训练输出

```
runs/{Trainer}_{Config}_{Timestamp}/
├── ckpt.pth          # 完整 checkpoint (权重 + 优化器 + 学习率调度器)
├── net.pth           # 仅网络权重 (用于测试/推理)
├── log_train.txt     # 训练日志
├── log_test.txt      # 测试日志
└── events.out.tfevents.*  # TensorBoard 事件
```

---

## 检查清单

### 训练前检查

- [ ] GPU 是否空闲 (`nvidia-smi`)
- [ ] 数据集路径是否正确 (`data/realiad/`)
- [ ] Conda 环境是否激活 (`conda activate restored_auto`)
- [ ] 配置文件是否存在 (`configs/vitad/vitad_realiad.py`)
- [ ] Batch size 是否适合当前 GPU 显存

### 测试前检查

- [ ] 权重文件是否存在 (`net.pth`)
- [ ] 数据集是否完整 (检查 `data/realiad/{class}/{class}.json`)
- [ ] 测试类别是否正确 (`data.cls_names`)

### 可视化前检查

- [ ] 权重文件是否存在
- [ ] 输出目录是否已存在 (避免覆盖)
- [ ] 采样数量是否合理 (`data.max_ng_per_cls`)

---

## 性能参考

### Real-IAD 数据集

| 模型 | GPU | Batch Size | 每轮迭代数 | 预计时间 |
|------|-----|------------|------------|----------|
| ViTAD | RTX 3090 | 48 | ~242,500 | ~3 小时 (100 epochs) |
| InvAD | RTX 3090 | 48 | ~242,500 | ~3 小时 (100 epochs) |
| RD | RTX 3090 | 96 | ~121,250 | ~1.5 小时 (100 epochs) |
| UniAD | RTX 3090 | 48 | ~242,500 | ~3 小时 (100 epochs) |

### 抽样测试时间

| 采样数量 | 总样本数 | 预计时间 |
|----------|----------|----------|
| 5 张/类 | 150 | < 1 分钟 |
| 10 张/类 | 300 | < 2 分钟 |
| 20 张/类 | 600 | < 4 分钟 |

---

## 重要提示

1. **抽样是确定性的**: 测试模式下**不会随机打乱**,每次运行结果一致
2. **可视化目录会覆盖**: 重新运行相同 `vis_dir` 会覆盖之前的结果
3. **权重只在最后保存**: 训练只在最后一个 epoch 保存 `ckpt.pth` 和 `net.pth`
4. **DDP 是正常的**: 测试会启动分布式进程,这是框架设计,无需担心
5. **使用 nohup**: 长时间训练务必使用 `nohup`,否则会话中断会导致训练终止

---

## 故障排查

### 问题 1: 测试卡住不动

**症状**: 一直显示 `==> Starting testing with 1 nodes x 1 GPUs`

**解决**:
```bash
# 添加抽样参数减少样本数量
data.ng_only=True data.max_ng_per_cls=10

# 或跳过评估只做数据加载测试
skip_eval=True data.ng_only=True data.max_ng_per_cls=10
```

### 问题 2: 权重文件不存在

**症状**: `FileNotFoundError: net.pth`

**解决**:
```bash
# 检查权重路径
ls runs/Real-IAD-weights/{model}/net.pth

# 如果不存在,先训练模型
nohup bash -c 'source ~/.conda/envs/restored_auto/bin/activate && CUDA_VISIBLE_DEVICES=0 python run.py -c configs/{model}/{model}_realiad.py -m train' > logs/{model}_realiad.log 2>&1 &
```

### 问题 3: GPU 显存不足

**症状**: `RuntimeError: CUDA out of memory`

**解决**:
```bash
# 减小 batch size
data.batch_size=24  # ViTAD/InvAD/UniAD
data.batch_size=48  # RD
```

### 问题 4: 路径错误

**症状**: `Path does not exist: ...`

**解决**:
```bash
# 检查数据集是否存在
ls data/realiad/

# 检查 JSON 文件是否存在
ls data/realiad/audiojack/audiojack.json

# 生成缺失的 JSON 文件
python data/gen_benchmark/realiad.py
```

---

## 最佳实践

1. **抽样测试优先**: 先用 `data.max_ng_per_cls=10` 快速验证,再全量测试
2. **可视化单独运行**: 测试和可视化分开,避免长时间占用 GPU
3. **后台训练**: 使用 `nohup` 保护训练进程
4. **日志监控**: 定期 `tail -f logs/{model}.log` 查看进度
5. **多卡并行**: 不同模型用不同 GPU 同时训练/测试
6. **定期备份**: 训练完成后及时备份 `net.pth` 权重文件

---

## 命令速查表

```bash
# 快速测试 (10 NG 每类)
python run.py -c configs/{model}/{model}_realiad.py -m test data.ng_only=True data.max_ng_per_cls=10

# 可视化 (10 NG 每类)
python run.py -c configs/{model}/{model}_realiad.py -m test vis=True vis_dir=runs/vis_{model}_realiad_ng10 data.ng_only=True data.max_ng_per_cls=10

# 完整测试
python run.py -c configs/{model}/{model}_realiad.py -m test

# 后台训练
nohup bash -c 'source ~/.conda/envs/restored_auto/bin/activate && CUDA_VISIBLE_DEVICES={GPU} python run.py -c configs/{model}/{model}_realiad.py -m train' > logs/{model}_realiad.log 2>&1 &

# 查看日志
tail -f logs/{model}_realiad.log

# 查看进度
grep "Train:" logs/{model}_realiad.log | tail -5

# 检查 GPU
nvidia-smi
```

---

**零代码修改,纯参数驱动。直接复制粘贴命令即可完成任务。**
