from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from autopipe.config import default_paths
from autopipe.io_utils import read_json


def _validate_exp_schema(exp: Dict[str, Any], path: Path) -> List[str]:
    errors: List[str] = []
    for key in ["exp_id", "cfg_path", "trainer"]:
        if not exp.get(key):
            errors.append(f"{path}: missing '{key}'")

    if "nproc" in exp:
        try:
            nproc = int(exp["nproc"])
            if nproc <= 0:
                errors.append(f"{path}: nproc must be > 0")
        except Exception:
            errors.append(f"{path}: nproc must be int-like")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Lightweight autopipe validation (no training).")
    ap.add_argument("--repo-root", default=".", help="Path to repo root (default: .)")
    ap.add_argument("--queue-dir", default=None, help="Override queue dir (default: autopipe/queue)")
    ap.add_argument("--print-cmds", action="store_true", help="Print constructed train/vis commands.")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    paths = default_paths(repo_root)
    queue_dir = Path(args.queue_dir).resolve() if args.queue_dir else paths.queue_dir

    if not queue_dir.exists():
        print(f"[selftest] queue dir not found: {queue_dir}", file=sys.stderr)
        sys.exit(2)

    exps = sorted(queue_dir.glob("*.json"))
    if not exps:
        print(f"[selftest] no experiments found under: {queue_dir}", file=sys.stderr)
        sys.exit(2)

    errors: List[str] = []
    for p in exps:
        try:
            exp = read_json(p)
        except json.JSONDecodeError as e:
            errors.append(f"{p}: invalid json ({e})")
            continue
        errors.extend(_validate_exp_schema(exp, p))

        if args.print_cmds:
            nproc = int(exp.get("nproc", 4))
            train_cmd = [
                "torchrun",
                f"--nproc_per_node={nproc}",
                "run.py",
                "-c",
                exp["cfg_path"],
                "-m",
                "train",
            ] + list(exp.get("train_opts", []))
            vis_cmd = [
                "python",
                "run.py",
                "-c",
                exp["cfg_path"],
                "-m",
                "test",
                "vis=True",
            ] + list(exp.get("vis_opts", []))
            print(f"[selftest] {p.name}")
            print("  train:", " ".join(train_cmd))
            print("  vis:  ", " ".join(vis_cmd))

    if errors:
        print("[selftest] FAILED", file=sys.stderr)
        for e in errors:
            print(" -", e, file=sys.stderr)
        sys.exit(1)

    print(f"[selftest] OK ({len(exps)} experiments)")


if __name__ == "__main__":
    main()

