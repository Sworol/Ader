import json
import os
import random
import subprocess
import time

def main():
    print("开始构建微缩版 Real-IAD 测试脚本...")
    data_dir = "data/realiad"
    
    if not os.path.exists(data_dir):
        print(f"错误: 找不到数据集目录 {data_dir}")
        return

    json_files = [f for f in os.listdir(data_dir) if f.endswith(".json") and f != "meta.json"]
    classes = [f.split('.')[0] for f in json_files]
    classes.sort()
    
    print(f"发现 {len(classes)} 个类别。")
    
    # 构建命令
    # 我们并不需要修改底层代码，只需要限制每个类的测试就行，但由于 run.py 不支持直接按比例截断单个类别，
    # 我们可以退而求其次：从这 30 个类别中，随机抽取 3 个具有代表性的类别进行完整可视化测试。
    # 这样既能看到“总体”在不同材质/形状上的效果，又把总计算量控制在 MVTec 的量级（3个类约一万多张图）。
    
    selected_classes = ["audiojack", "pcb", "zipper"] # 选几个差异比较大的类
    
    print(f"为了快速查看总体效果，抽取 3 个典型类别进行测试: {selected_classes}")
    
    cls_names_str = "['" + "', '".join(selected_classes) + "']"
    
    cmd = (
        "source /anaconda3/etc/profile.d/conda.sh && conda activate ader && "
        "export HF_ENDPOINT=https://hf-mirror.com && "
        f"CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m test "
        f"--vis --vis_dir quick_vis_output "
        f"data.cls_names=\"{cls_names_str}\" "
        f"logging.test_log_per=5 "
        f"trainer.data.num_workers_per_gpu=2"
    )
    
    print("\n执行命令:")
    print(cmd)
    print("\n")
    
    # 写入一个快捷脚本文件
    with open("run_quick_vis.sh", "w") as f:
        f.write("#!/bin/bash\n")
        f.write(cmd + "\n")
    
    os.chmod("run_quick_vis.sh", 0o755)
    print("已生成快捷执行脚本: run_quick_vis.sh")
    print("您可以直接运行 ./run_quick_vis.sh 来启动这个微缩版测试。")

if __name__ == "__main__":
    main()
