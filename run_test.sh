#!/bin/bash
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /anaconda3/etc/profile.d/conda.sh
conda activate ader
export CUDA_VISIBLE_DEVICES=0
python run.py -c configs/vitad/vitad_realiad -m test --vis --vis_dir quick_vis_output data.test_limit=50 logging.test_log_per=5 trainer.data.num_workers_per_gpu=2 model_t.kwargs.pretrained=False model.kwargs.checkpoint_path="'runs/Real-IAD-weights/vitad/net.pth'"
