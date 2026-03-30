# Task Overview (2026-03-30, Asia/Shanghai)

## 背景时间线
- 2026-03-27：SimpleNet 训练与 NG 可视化已完成，可视化结果位于 `runs/vis_shared_ng10/simplenet_realiad/…`。
- 2026-03-27 ~ 2026-03-28 凌晨：RealNet 4 卡 DDP 训练推进到约 8.7%（日志中最后成功迭代记录在 `logs/train_realnet_realiad.log`，迭代 63,350 / 727,600）。
- 2026-03-28 03:29：系统 OOM Killer 触发，`python run.py -c configs/realnet/...` 的 rank2 进程 (PID 2266084, UID 997) 被 `SIGKILL`，RealNet 训练终止。
- 2026-03-28 傍晚：尝试用 `train_supervisor.py --start realnet` 续跑，初始化阶段即报 `FileNotFoundError: 'data/realiad'`——`data/` 软链接仍指向 `/home/datasets/zjx/Ader/data/`，但该目录只剩下代码文件，Real-IAD 数据已不在服务器上。
- 2026-03-29：Real-IAD 数据已恢复，JSON 已重新生成。
- 2026-03-29 下午：RealNet 重新启动 batch=12 训练，但速度过慢（约 50 小时），为优先完成 InvAD 而终止。
- 2026-03-29 晚上：InvAD 训练启动，2026-03-30 凌晨完成。
- 2026-03-30 上午：InvAD 和 RD 可视化进行中。

## 当前状态

### 训练进度
| 模型 | 状态 | 完成时间 | Checkpoint | 可视化 |
|------|------|----------|------------|--------|
| **InvAD** | ✅ 完成 | 05:37 (6h20m) | `runs/InvADTrainer_configs_invad_invad_realiad_20260329-231651/` | ✅ 完成 |
| **RD** | ✅ 完成 | 16:17 (3/29) | `/home/datasets/zjx/Ader/runs/RDTrainer_configs_rd_rd_realiad_20260329-035117/` | 🔄 进行中 |
| SimpleNet | ✅ 完成 | - | - | ✅ 完成 |
| RealNet | ⏸️ 已暂停 | - | `logs/train_realnet_realiad_new.log` (10%) | ⏸️ 待启动 |
| RD++ | ⏸️ 待启动 | - | - | ⏸️ 待启动 |
| MambaAD | ⏸️ 待启动 | - | - | ⏸️ 待启动 |

### GPU 占用
- GPU 0,1,2,3：RD 可视化进行中

### 代码改动 (2026-03-29/30)
1. **`trainer/_base_trainer.py`**：
   - 新增"每完成 10% 迭代保存一次 checkpoint"的逻辑
   - `save_checkpoint` 判断条件改为 `iter < iter_full`（原来是 `epoch < epoch_full`）
2. **`trainer/*_trainer.py`**：修复 `skip_eval=True` 未生效的问题（invad, cfa, uniad, realnet, patchcore, cflow）
3. **`train_supervisor.py`**：已修复 slug 计算
4. **DTD 数据软链接**：`data/dtd -> /home/ufile/group_1/Workings_ljx/dtd-r1.0.1/dtd`

## 待办任务
- [x] 恢复 Real-IAD 数据
- [x] 重新生成 JSON
- [x] InvAD 训练
- [x] InvAD 可视化
- [x] RD 训练
- [x] RD 可视化 (进行中)
- [ ] RealNet 训练优化（batch=8 太慢，需调参）
- [ ] RD++ 训练
- [ ] MambaAD 训练

## 可视化结果
- InvAD：`runs/vis_shared_ng10/invad_realiad/invad/realiad/`
- RD：`runs/vis_shared_ng10/rd_realiad/` (进行中)
- SimpleNet：`runs/vis_shared_ng10/simplenet_realiad/`

## 参考路径/日志
- 项目目录：`/home/ufile/group_3/zjx/Ader`
- 数据根目录：`data/realiad`
- DTD 数据：`data/dtd`（软链接）
- InvAD 日志：`logs/train_invad_realiad.log`
- InvAD checkpoint：`runs/InvADTrainer_configs_invad_invad_realiad_20260329-231651/`
- RD checkpoint：`/home/datasets/zjx/Ader/runs/RDTrainer_configs_rd_rd_realiad_20260329-035117/`
- 检查点：`runs/<Trainer>_<slug>_<timestamp>/`
- 可视化输出：`runs/vis_shared_ng10/<model>_realiad/...`
