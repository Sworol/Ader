#!/bin/bash

# 简单版：等待当前训练完成，然后开始下一个模型

# 等待函数
wait_for_training() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 监控训练进度..."
    while ps aux | grep -v grep | grep "python.*run.py" > /dev/null 2>&1; do
        # 每分钟显示一次进度
        if [ -f /root/ADer/train.log ]; then
            progress=$(tail -1 /root/ADer/train.log 2>/dev/null | grep -oP '\d+\.\d+(?=%)' | tail -1)
            if [ -n "$progress" ]; then
                echo "[$(date '+%H:%M:%S')] 进度: ${progress}%"
            fi
        fi
        sleep 60
    done
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 训练已完成"
}

# 使用示例
usage() {
    echo "用法:"
    echo "  $0 start <config> <model_name>  - 开始训练指定模型"
    echo "  $0 wait                       - 等待当前训练完成"
    echo "  $0 status                     - 查看当前训练状态"
    echo ""
    echo "示例:"
    echo "  $0 start configs/vitad/vitad_realiad.py ViTAD"
    echo "  $0 wait"
}

case "$1" in
    start)
        if [ -z "$2" ]; then
            echo "错误: 请指定配置文件"
            usage
            exit 1
        fi
        MODEL_NAME=${3:-"Model"}
        echo "[$(date)] 开始训练: $MODEL_NAME"
        cd /root/ADer
        CUDA_VISIBLE_DEVICES=0 python run.py -c $2 -m train > /root/ADer/train.log 2>&1 &
        echo "[$(date)] 训练已启动 (PID: $!)"
        ;;
    wait)
        wait_for_training
        ;;
    status)
        if ps aux | grep -v grep | grep "python.*run.py" > /dev/null 2>&1; then
            echo "训练正在进行中"
            tail -3 /root/ADer/train.log
        else
            echo "没有正在运行的训练"
        fi
        ;;
    *)
        usage
        ;;
esac
