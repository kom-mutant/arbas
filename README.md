# ARBAS

ARBAS studies how an orchestrator can delegate software engineering tasks to language models under a compute budget. A rollout produces a Git patch. Training uses SWE-smith test results for the policy reward. Evaluation exports predictions for the SWE-bench Verified harness.

## Follow one rollout

1. The [training worker](arbas/training/worker.py) opens an isolated [Docker workspace](arbas/sandbox.py).
2. [solve](arbas/agents.py) runs a single agent or an orchestrator. The orchestrator assigns research, editing and verification to subagents. [Tools](arbas/workspace.py) operate on the same checkout.
3. [ORACLE](arbas/routing/oracle.py) can select a model per assignment using [LinUCB](arbas/routing/linucb.py). Reasoning effort is configured separately.
4. The worker captures the patch, [grades test results](arbas/evaluation/grading.py) and publishes the reward. [Verified](arbas/evaluation/verified.py) uses the same solver and a separate evaluation procedure.

## Local checks

Use Python 3.12 and a virtual environment. These checks use local fixtures and require no provider key. Tests requiring the training stack are skipped when it is unavailable.

```bash
python -m pip install -e '.[worker,dev]'
python -m pytest -q tests/arbas tests/verl/test_trainer_prefetch.py
bash scripts/run.sh --help
```

## Training and evaluation

Follow the [training guide](docs/arbas/TRAINING.md) for Linux setup, external datasets, Docker, GPU requirements, Slurm and resuming a run. Provider checks and training can incur charges.

[Base settings](configs/training.yaml) and chat templates live in `configs/`. The ten-task pilots use [a fixed model](experiments/pilot_qwen_fixed.yaml) or [adaptive routing](experiments/pilot_qwen_oracle.yaml). Their model pools differ, so the comparison alone cannot establish the effect of routing.

See the [architecture](docs/arbas/ARCHITECTURE.md), [research questions](docs/arbas/RESEARCH.md) and [experiment log](docs/arbas/RESEARCH_LOG.md) for assumptions and evidence.

This repository includes a modified copy of Microsoft's [Agent Lightning](https://github.com/microsoft/agent-lightning) in `agentlightning/`. The distribution retains the upstream package name. Install it in a dedicated environment. See [LICENSE](LICENSE).
