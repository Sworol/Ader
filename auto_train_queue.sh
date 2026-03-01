#!/bin/bash

# 训练队列配置
# 格式: "模型名称 配置文件"
MODELS=(
    "ViTAD configs/vitad/vitad_realiad.py"
    "InvAD-lite configs/invad/invad_lite/lite_realiad.py"
    "RD++ configs/benchmark/rd++/rd++_256_100e.py"
    "MambaAD configs/benchmark/mambaad/mambaad_256_100e.py"
)

# 日志目录
LOG_DIR="/root/ADer/runs"
TRAIN_LOG="/root/ADer/train.log"

check_training() {
    # 检查训练进程是否在运行
    if ps aux | grep -v grep | grep "python.*run.py" > /dev/null; then
        return 0  # 正在运行
    else
        return 1  # 已停止
    }
}

get_latest_dir() {
    # 获取最新的训练目录
    ls -td $LOG_DIR/InvADTrainer_* 2>/dev/null | head -1
}

wait_for_training() {
    echo "[$(date)] 等待训练完成..."
    while check_training; do
        sleep 60
    done
    echo "[$(date)] 训练已完成"
}

# 开始队列训练
echo "[$(date)] 开始自动训练队列"
echo "待训练模型数量: ${#MODELS[@]}"

for model_info in "${MODELS[@]}"; do
    read -r model_name config <<< "$model_info"
    
    echo ""
    echo "=========================================="
    echo "[$(date)] 开始训练: $model_name"
    echo "配置文件: $config"
    echo "=========================================="
    
    # 启动训练
    cd /root/ADer
    CUDA_VISIBLE_DEVICES=0 python run.py -c $config -m train > $TRAIN_LOG 2>&1 &
    TRAIN_PID=$!
    
    # 等待训练完成
    wait_for_training
    
    # 检查训练是否成功（可以检查是否有checkpoint）
    latest_dir=$(get_latest_dir)
    if [ -f "$latest_dir/net.pth" ]; then
        echo "[$(date)] $model_name 训练成功完成"
    else
        echo "[$(date)] $model_name 训练可能失败，请检查日志"
    fi
    
    # 等待一段时间再开始下一个
    sleep 10
done

echo ""
echo "[$(date)] 所有模型训练完成！"
