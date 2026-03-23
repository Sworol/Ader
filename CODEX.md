# Real-IAD Sampling Test Guide

## 任务目标
在 Real-IAD 数据集上进行抽样测试，避免测试时卡住。需求是每个类抽样固定数量的 NG（异常）图片。

## 实现方案

**无需修改代码**，现有功能已支持：

```bash
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad -m test \
  data.ng_only=True \
  data.max_ng_per_cls=10
```

## 关键参数

| 参数 | 说明 |
|------|------|
| `data.ng_only=True` | 只过滤 NG（异常）样本 |
| `data.max_ng_per_cls=10` | 每个类最多取 10 张 NG 图片 |

## 验证结果

```
Test classes: 30 classes
Per class NG counts: 10 per class
Total test samples: 300 (30 × 10)
```

## 底层逻辑

文件：`data/ad_dataset.py` 第 118-120 行

```python
if (not self.train) and self.max_ng_per_cls > 0:
    data_cls_all = [d for d in data_cls_all if d['anomaly'] == 1][:self.max_ng_per_cls]
```

先过滤出所有 NG 样本，然后按文件顺序取前 N 张。

## 完整测试命令示例

### RD 模型测试（每个类 10 张 NG）
```bash
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rd/rd_realiad -m test \
  data.ng_only=True \
  data.max_ng_per_cls=10
```

### RD++ 模型测试（每个类 10 张 NG）
```bash
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/rdpp/rdpp_realiad -m test \
  data.ng_only=True \
  data.max_ng_per_cls=10
```

### 自定义采样数量
```bash
# 每个类 20 张 NG
data.max_ng_per_cls=20

# 每个类 5 张 NG
data.max_ng_per_cls=5
```

### 只测试特定类别
```bash
# 只测试 audiojack 类
data.cls_names=['audiojack'] data.ng_only=True data.max_ng_per_cls=10
```

## 注意事项

1. **当前是按文件顺序取前 N 张**，不是随机采样
2. Real-IAD 权重路径已配置在 config 中：
   - RD: `runs/Real-IAD-weights/rd/net.pth`
   - RD++: `runs/Real-IAD-weights/rdpp/net.pth`
3. 测试会启动分布式进程（`torch.distributed.launch`），这是正常现象
4. Checkpoint 只在最后一个 epoch 保存，中断训练不会保存 checkpoint

## 需要随机采样吗？

如果需要**随机采样**而不是按顺序取前 N 张，修改 `data/ad_dataset.py`:

在文件开头添加 `import random`（已有），然后修改过滤逻辑：

```python
# 当前逻辑（第 118-120 行）
if (not self.train) and self.max_ng_per_cls > 0:
    data_cls_all = [d for d in data_cls_all if d['anomaly'] == 1][:self.max_ng_per_cls]

# 修改为随机采样
if (not self.train) and self.max_ng_per_cls > 0:
    ng_samples = [d for d in data_cls_all if d['anomaly'] == 1]
    if len(ng_samples) > self.max_ng_per_cls:
        data_cls_all = random.sample(ng_samples, self.max_ng_per_cls)
    else:
        data_cls_all = ng_samples
```

## 常见问题

### Q: 进度不显示？
A: 测试批大小是 32，300 个样本只需 10 个 batch，很快完成。可以加 `skip_eval=True` 跳过评估只看数据加载。

### Q: 如何看抽样是否生效？
A: 查看日志中 `data.test_length` 应为 `max_ng_per_cls * 类别数`（如 10 × 30 = 300）

### Q: 权重文件不存在？
A: 下载权重到对应路径：
```bash
mkdir -p runs/Real-IAD-weights/rd
wget -O runs/Real-IAD-weights/rd/net.pth <权重URL>
```
