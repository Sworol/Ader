#!/bin/bash
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /anaconda3/etc/profile.d/conda.sh
conda activate ader
export CUDA_VISIBLE_DEVICES=0

# 这是最纯净、最底层的单线程运行模式，强行剥离所有引发死锁的 DDP 外壳
python run.py -c configs/vitad/vitad_realiad -m test \
--vis --vis_dir quick_vis_output \
data.cls_names="['audiojack']" \
logging.test_log_per=1 \
trainer.data.num_workers_per_gpu=0 \
dist=False \
world_size=1 \
model_t.kwargs.pretrained=False \
model.kwargs.checkpoint_path="'runs/Real-IAD-weights/vitad/net.pth'"
