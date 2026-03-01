#!/bin/bash

cd /root/ADer

echo "========================================="
echo "重新安装 ADer 环境（跳过 mamba_ssm）"
echo "========================================="

echo "[1/4] 安装 PyTorch 和 CUDA 依赖..."
pip3 install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118

echo "[2/4] 安装基础依赖包..."
pip3 install timm==0.8.15dev0 mmselfsup pandas transformers openpyxl imgaug numba numpy tensorboard fvcore accimage Ninja

echo "[3/4] 安装 mmdet 和其他核心依赖..."
pip3 install mmdet==2.25.3
pip3 install --upgrade protobuf==3.20.1 scikit-image faiss-gpu
pip3 install adeval

echo "[4/4] 安装额外的工具包（跳过 mamba_ssm）..."
pip3 install fastprogress geomloss FrEIA fvcore==0.1.5.post20221221

echo "========================================="
echo "安装完成！"
echo "========================================="

python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"

echo "环境验证完成！"
echo "注意：mamba_ssm 已跳过，MambaAD 方法将无法使用"
