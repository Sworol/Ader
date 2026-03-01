#!/bin/bash

cd /root/ADer/data

echo "========================================="
echo "开始解压 Real-IAD 数据集"
echo "========================================="

mkdir -p realiad
cd realiad_512

files=(
    "audiojack.zip"
    "bottle_cap.zip"
    "button_battery.zip"
    "end_cap.zip"
    "eraser.zip"
    "fire_hood.zip"
    "mint.zip"
    "mounts.zip"
    "pcb.zip"
    "phone_battery.zip"
    "plastic_nut.zip"
    "plastic_plug.zip"
    "porcelain_doll.zip"
    "regulator.zip"
    "rolled_strip_base.zip"
    "sim_card_set.zip"
    "switch.zip"
    "tape.zip"
    "terminalblock.zip"
    "toothbrush.zip"
    "toy.zip"
    "toy_brick.zip"
    "transistor1.zip"
    "usb.zip"
    "usb_adaptor.zip"
    "u_block.zip"
    "vcpill.zip"
    "wooden_beads.zip"
    "woodstick.zip"
    "zipper.zip"
)

total=${#files[@]}
current=0

for file in "${files[@]}"; do
    if [ -f "$file" ]; then
        current=$((current + 1))
        echo "========================================="
        echo "[$current/$total] 正在解压: $file"
        echo "========================================="
        
        unzip -q "$file" -d ../realiad/
        
        if [ $? -eq 0 ]; then
            echo "✓ $file 解压成功"
        else
            echo "✗ $file 解压失败"
        fi
        echo ""
    else
        echo "⚠ $file 不存在，跳过"
    fi
done

echo "========================================="
echo "所有文件解压完成！"
echo "========================================="

cd /root/ADer/data/realiad
echo "解压后的目录结构："
ls -lh
