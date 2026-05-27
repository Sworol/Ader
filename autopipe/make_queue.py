from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Any, Dict, List

from autopipe.config import default_paths
from autopipe.io_utils import atomic_write_json, now_ts


def mvtec_all_specs() -> List[Dict[str, Any]]:
    # Matches the earlier MVTec pipeline selection in this repo.
    return [
        dict(key="vitad", cfg_path="configs/vitad/vitad_mvtec.py", trainer="ViTADTrainer"),
        dict(key="uniad", cfg_path="configs/uniad/uniad_mvtec.py", trainer="UniADTrainer"),
        dict(key="rd", cfg_path="configs/rd/rd_mvtec.py", trainer="RDTrainer"),
        dict(key="rdpp", cfg_path="configs/rdpp/rdpp_mvtec.py", trainer="RDPTrainer"),
        dict(key="invad", cfg_path="configs/invad/invad_mvtec.py", trainer="InvADTrainer"),
        dict(key="destseg", cfg_path="configs/destseg/destseg_mvtec.py", trainer="DeSTSegTrainer"),
        dict(key="mambaad", cfg_path="configs/benchmark/mambaad/mambaad_256_300e.py", trainer="MAMBAADTrainer"),
        dict(key="simplenet", cfg_path="configs/benchmark/simplenet/simplenet_256_300e.py", trainer="SimpleNetTrainer"),
        dict(key="realnet", cfg_path="configs/benchmark/realnet/realnet_256_300e.py", trainer="RealNetTrainer"),
    ]


def build_exp(spec: Dict[str, Any]) -> Dict[str, Any]:
    exp_id = f"{spec['key']}_{uuid.uuid4().hex[:8]}"
    key = str(spec.get("key", "")).strip().lower()
    # Defaults that can be overridden per-model below.
    train_opts: List[str] = [
        "trainer.skip_eval=True",
    ]
    vis_opts: List[str] = [
        "vis=True",
        "skip_eval=True",
    ]

    # Model-specific overrides to keep the pipeline fully offline/reproducible.
    # These avoid `timm`/HF downloads and fix DDP stability issues.
    if key == "mambaad":
        # MAMBAAD uses a ResNet34 teacher in this repo.
        train_opts += [
            "model_t.kwargs.pretrained=False",
            "model_t.kwargs.checkpoint_path='model/pretrain/resnet34-b627a593.pth'",
            "trainer.find_unused_parameters=True",
        ]
        vis_opts += [
            "model_t.kwargs.pretrained=False",
            "model_t.kwargs.checkpoint_path='model/pretrain/resnet34-b627a593.pth'",
            "trainer.find_unused_parameters=True",
        ]
    elif key == "realnet":
        # RealNet's config manages its own backbone checkpoint_path; do not inject
        # `model_t.*` here (it doesn't use a teacher in the same way).
        # Skip visualization by default to keep runtime predictable.
        vis_opts = []
    elif key == "destseg":
        # DeSTSeg uses a ResNet18 teacher; force local weights for both train/vis.
        train_opts += [
            "model_t.kwargs.pretrained=False",
            "model_t.kwargs.checkpoint_path='model/pretrain/resnet18-f37072fd.pth'",
            "trainer.find_unused_parameters=True",
        ]
        vis_opts += [
            "model_t.kwargs.pretrained=False",
            "model_t.kwargs.checkpoint_path='model/pretrain/resnet18-f37072fd.pth'",
            "trainer.find_unused_parameters=True",
        ]
    return {
        "exp_id": exp_id,
        "key": spec["key"],
        "cfg_path": spec["cfg_path"],
        "trainer": spec["trainer"],
        "created_at": now_ts(),
        "status": "pending",
        "attempt": 0,
        "max_retries": 2,
        "retry_sleep": 60,
        "oom_batch_candidates": [32, 16, 8, 4],
        "gpus": "0,1,2,3",
        "nproc": 4,
        "train_opts": train_opts,
        "vis_opts": vis_opts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="mvtec_all", choices=["mvtec_all"])
    ap.add_argument("--repo-root", default=".", help="Path to repo root (default: .)")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    paths = default_paths(repo_root)
    paths.queue_dir.mkdir(parents=True, exist_ok=True)

    specs = mvtec_all_specs()
    for spec in specs:
        exp = build_exp(spec)
        out = paths.queue_dir / f"{exp['exp_id']}.json"
        atomic_write_json(out, exp)
        print(out)


if __name__ == "__main__":
    main()
