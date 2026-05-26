# autopipe (JSON)

Minimal pipeline runner for Ader that supports:

- JSON-backed experiment queue (`autopipe/queue/*.json`)
- Worker that runs `run.py` train and then full visualization
- Scheduler that starts pending jobs, detects failures, and retries

This is intentionally repo-local and does not require modifying core training code.

## Quick Start

1. Use conda env `ader`.
2. Ensure `data/mvtec/meta.json` exists (`python data/gen_benchmark/mvtec.py`).
3. Create experiments:

```bash
python -m autopipe.make_queue --preset mvtec_all
```

4. Start scheduler:

```bash
python -m autopipe.scheduler --poll-seconds 30
```

Outputs:

- `autopipe/runs/<exp_id>/attempt_###/train.log`
- `autopipe/runs/<exp_id>/attempt_###/vis.log`
- `autopipe/runs/<exp_id>/status.json`

