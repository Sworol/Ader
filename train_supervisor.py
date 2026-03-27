#!/usr/bin/env python3
"""
Sequential training supervisor for Real-IAD models.

Launches each configured model on four GPUs (defaults to 0,1,2,3),
waits for the job to finish, then triggers a deterministic visualization run
that uses the same NG samples (data.ng_only=True, data.max_ng_per_cls=10).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


LOG_DIR = Path("logs")
RUNS_DIR = Path("runs")
VIS_ROOT = RUNS_DIR / "vis_shared_ng10"


@dataclass(frozen=True)
class Task:
    key: str
    config: str
    trainer: str
    vis_tag: str
    train_log: str
    vis_log: str


TASKS: List[Task] = [
    Task(
        key="mambaad",
        config="configs/benchmark/mambaad/mambaad_realiad_256_100e.py",
        trainer="MAMBAADTrainer",
        vis_tag="mambaad_realiad",
        train_log="logs/train_mambaad_realiad.log",
        vis_log="logs/vis_mambaad_realiad.log",
    ),
    Task(
        key="simplenet",
        config="configs/simplenet/simplenet_realiad.py",
        trainer="SimpleNetTrainer",
        vis_tag="simplenet_realiad",
        train_log="logs/train_simplenet_realiad.log",
        vis_log="logs/vis_simplenet_realiad.log",
    ),
    Task(
        key="realnet",
        config="configs/realnet/realnet_realiad.py",
        trainer="RealNetTrainer",
        vis_tag="realnet_realiad",
        train_log="logs/train_realnet_realiad.log",
        vis_log="logs/vis_realnet_realiad.log",
    ),
    Task(
        key="rdpp",
        config="configs/rdpp/rdpp_realiad.py",
        trainer="RDPTrainer",
        vis_tag="rdpp_realiad",
        train_log="logs/train_rdpp_realiad.log",
        vis_log="logs/vis_rdpp_realiad.log",
    ),
    Task(
        key="invad",
        config="configs/invad/invad_realiad.py",
        trainer="InvADTrainer",
        vis_tag="invad_realiad",
        train_log="logs/train_invad_realiad.log",
        vis_log="logs/vis_invad_realiad.log",
    ),
]


def parse_args() -> argparse.Namespace:
    keys = [task.key for task in TASKS]
    parser = argparse.ArgumentParser(description="Sequential training supervisor")
    parser.add_argument(
        "--start",
        choices=keys,
        default=keys[0],
        help="First task key to execute (defaults to the head of the queue).",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        choices=keys,
        help="Optional subset (in TASKS order). If omitted, runs every task from --start onward.",
    )
    parser.add_argument(
        "--gpus",
        default="0,1,2,3",
        help="Comma-separated GPU ids to expose via CUDA_VISIBLE_DEVICES (default: 0,1,2,3).",
    )
    parser.add_argument(
        "--nproc",
        type=int,
        default=4,
        help="Number of processes per node passed to torch.distributed.launch (default: 4).",
    )
    parser.add_argument(
        "--wait-session",
        help="Optional tmux session name to wait for before starting (e.g., train_uniad).",
    )
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=60,
        help="Polling interval (seconds) while waiting for an existing session (default: 60).",
    )
    parser.add_argument(
        "--skip-vis",
        action="store_true",
        help="Skip visualization runs (only perform training).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned commands without executing them.",
    )
    return parser.parse_args()


def wait_for_tmux(session: str, poll: int) -> None:
    print(f"[supervisor] Waiting for tmux session '{session}' to finish...", flush=True)
    while True:
        result = subprocess.run(
            ["tmux", "has-session", "-t", session],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            print(f"[supervisor] Session '{session}' is gone; continuing.", flush=True)
            break
        time.sleep(poll)


def iter_tasks(start_key: str, subset: Optional[Iterable[str]]) -> List[Task]:
    lookup: Dict[str, Task] = {task.key: task for task in TASKS}
    active = [lookup[key] for key in subset] if subset else TASKS
    start_seen = False
    ordered: List[Task] = []
    for task in active:
        if start_seen or task.key == start_key:
            start_seen = True
            ordered.append(task)
    if not ordered:
        raise ValueError(f"--start '{start_key}' is not part of the requested task list.")
    return ordered


def run_command(cmd: List[str], log_path: Path, env: Dict[str, str], dry_run: bool) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    printable = " ".join(cmd)
    if dry_run:
        print(f"[dry-run] {printable} -> {log_path}")
        return
    print(f"[supervisor] Running: {printable}")
    print(f"[supervisor] Live log: {log_path}")
    with open(log_path, "ab", buffering=0) as log_file:
        log_file.write(f"\n==== COMMAND: {printable}\n".encode())
        log_file.flush()
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Command failed with exit code {ret}: {printable}")


def config_slug(config: str) -> str:
    dotted = config.replace(".py", "").replace("/", ".")
    return dotted.replace(".", "_")


def latest_run_dir(trainer: str, config: str) -> Path:
    slug = config_slug(config)
    pattern = f"{trainer}_{slug}_*"
    candidates = sorted(
        RUNS_DIR.glob(pattern),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No run directory matches pattern runs/{pattern}")
    return candidates[0]


def run_visualization(task: Task, run_dir: Path, env: Dict[str, str], dry_run: bool) -> None:
    ckpt = run_dir / "net.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} not found. Did training finish successfully?")
    vis_dir = VIS_ROOT / task.vis_tag
    if vis_dir.exists() and not dry_run:
        shutil.rmtree(vis_dir)
    vis_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "run.py",
        "-c",
        task.config,
        "-m",
        "test",
        "vis=True",
        f"vis_dir={vis_dir.as_posix()}",
        "skip_eval=True",
        "data.ng_only=True",
        "data.max_ng_per_cls=10",
        f"model.checkpoint_path={ckpt.as_posix()}",
    ]
    run_command(cmd, Path(task.vis_log), env, dry_run)


def main() -> None:
    args = parse_args()
    if args.wait_session:
        wait_for_tmux(args.wait_session, args.poll_seconds)

    tasks = iter_tasks(args.start, args.only)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpus
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    for task in tasks:
        train_cmd = [
            "python",
            "-m",
            "torch.distributed.launch",
            "--use_env",
            f"--nproc_per_node={args.nproc}",
            "run.py",
            "-c",
            task.config,
            "-m",
            "train",
            "trainer.skip_eval=True",
        ]
        run_command(train_cmd, Path(task.train_log), env, args.dry_run)
        if args.skip_vis:
            continue
        run_dir = latest_run_dir(task.trainer, task.config)
        run_visualization(task, run_dir, env, args.dry_run)
        print(f"[supervisor] Completed {task.key}: runs/{run_dir.name}", flush=True)

    print("[supervisor] All requested tasks finished.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted by user.")
