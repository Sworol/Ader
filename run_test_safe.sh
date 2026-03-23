#!/bin/bash
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /anaconda3/etc/profile.d/conda.sh
conda activate ader
export CUDA_VISIBLE_DEVICES=0

# 我们依然只选3个具有代表性的类来跑，这样不需要破坏底层代码就能实现降本增效，而且绝对不会触发 DataLoader 切片死锁
# 并且强制设置 worker=0, dist=False 关闭所有并发机制
python run.py -c configs/vitad/vitad_realiad -m test --vis --vis_dir quick_vis_output data.cls_names="['audiojack', 'pcb', 'zipper']" logging.test_log_per=1 trainer.data.num_workers_per_gpu=0 dist=False model_t.kwargs.pretrained=False model.kwargs.checkpoint_path="'runs/Real-IAD-weights/vitad/net.pth'"
