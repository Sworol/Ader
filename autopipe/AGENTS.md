# Repository Guidelines

## Project Structure & Module Organization

This repository is a Python-based training/visualization framework. The `autopipe/` package is a lightweight, repo-local pipeline runner that manages JSON experiment queues and executes `run.py` without requiring changes to core training code.

- `autopipe/`: pipeline implementation (`scheduler.py`, `worker.py`, `agent.py`, `io_utils.py`, `guard.py`)
- `autopipe/queue/`: queued experiments as `*.json` (source of truth for what to run)
- `autopipe/runs/`: autopipe-managed run artifacts per experiment (`<exp_id>/attempt_###/…`)
- `autopipe/logs/`: scheduler logs (`scheduler_<exp_id>.log`)
- repo root `runs/`: trainer outputs written by `run.py` (used by `autopipe.worker` to locate `net.pth`)
- repo root `data/`: dataset symlink (do not copy large datasets into the repo)

## Build, Test, and Development Commands

Run commands from the repo root (`/home/ufile/group_3/zjx/Ader`):

```bash
conda activate ader
cd /home/ufile/group_3/zjx/Ader
python -m autopipe.make_queue --preset mvtec_all
python -m autopipe.scheduler --poll-seconds 30
```

- `python -m autopipe.make_queue …`: generates `autopipe/queue/*.json`.
- `python -m autopipe.scheduler …`: polls the queue, starts workers, retries failures.

## Coding Style & Naming Conventions

- Python: 4-space indentation, PEP 8 naming (`snake_case` for functions/vars, `PascalCase` for classes).
- Prefer small, targeted changes; keep default behavior stable (scheduler/worker are automation glue).
- Configuration lives in JSON (`autopipe/queue/*.json` and `autopipe/runs/<exp_id>/exp.json`); keep keys explicit (e.g., `cfg_path`, `trainer`, `gpus`, `nproc`).

## Testing Guidelines

No dedicated test suite is currently enforced in `autopipe/`. Validate changes by running a small queue and confirming:

- `autopipe/runs/<exp_id>/status.json` transitions `pending → running → success/failed`
- logs are written under `autopipe/runs/<exp_id>/attempt_###/`

## Commit & Pull Request Guidelines

- Commit messages generally follow Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`); short Chinese descriptions are acceptable when clearer.
- PRs should include: purpose, how to reproduce (exact command + relevant `exp.json`), and pointers to logs (`autopipe/logs/…` or `autopipe/runs/…`).

## Security & Configuration Tips

- Avoid committing secrets, tokens, or dataset contents.
- GPU/cluster behavior is controlled via `CUDA_VISIBLE_DEVICES`, `nproc`, and queue JSON; include these in bug reports.
