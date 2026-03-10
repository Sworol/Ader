#!/bin/bash
# Real-IAD 简单自动化脚本

echo "Real-IAD 自动化训练脚本"
echo "1. 等待下载完成"
while [ $(find data/ -name "*.zip" | wc -l) -lt 30 ]; do
    echo "已下载 $(find data/ -name "*.zip" | wc -l)/30+ 个文件，继续等待..."
    sleep 60
done

echo "2. 解压数据集"
mkdir -p data/realiad
cd data/
for zipfile in *.zip; do
    unzip -q "$zipfile" -d realiad/
done
cd ..

echo "3. 生成JSON文件"
python data/gen_benchmark/realiad.py

echo "4. 开始训练多个模型"

# 定义要训练的模型配置
MODEL_CONFIGS=(
    "configs/invad/invad_realiad.py"
    "configs/vitad/vitad_realiad.py"
    "configs/uniad/uniad_realiad.py"
)

for config in "${MODEL_CONFIGS[@]}"; do
    if [ -f "$config" ]; then
        echo "开始训练模型: $config"
        CUDA_VISIBLE_DEVICES=0 python run.py -c "$config" -m train
        echo "$config 训练完成"
    else
        echo "配置文件不存在: $config，跳过"
    fi
done

echo "所有模型训练完成"
