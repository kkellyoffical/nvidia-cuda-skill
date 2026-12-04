# nvidia-cuda

`nvidia-cuda` is an open-source skill package for Codex, OpenClaw, and similar agent systems that need to write or review deep learning code for NVIDIA GPUs.

The skill covers native CUDA C++, Python kernels, tensor layouts, PyTorch training and inference, and distributed execution. It starts with the operator contract and a library baseline, then measures candidates on the target GPU.

## What is inside

- [SKILL.md](SKILL.md) is the agent entry point.
- [Runtime and compatibility](references/runtime-support.md) explains driver, toolkit, wheel and compute capability checks.
- [C++ and Python operators](references/operators.md) covers library choice, custom kernels, framework registration and TensorRT deployment.
- [Operator selection and research](references/operator-research.md) connects recent releases and primary studies to experiments on a target workload.
- [Paired Gram matrix example](examples/tensor_gram/README.md) includes native C++, cuTile Python and a shared numerical check.
- [Workload and measurement notes](references/official-notes.md) cover training, serving, profiling and multi-GPU runs.

## Bundled tooling

The repository now includes reusable scripts:

- `scripts/cuda_env_probe.py`
- `scripts/check_training_stack.py`
- `scripts/benchmark_attention.py`
- `scripts/training_step_benchmark.py`
- `scripts/dataloader_benchmark.py`
- `scripts/nccl_smoke.py`
- `scripts/ddp_fsdp_smoke.py`

Example commands:

```bash
python scripts/cuda_env_probe.py --json
python scripts/check_training_stack.py path/to/project
python scripts/benchmark_attention.py --list-flash-impls
python scripts/benchmark_attention.py --backend cudnn --dtype bf16 --seq 4096 --compile
python scripts/training_step_benchmark.py --dtype bf16 --compile --iters 10
python scripts/dataloader_benchmark.py --pin-memory --num-workers 8 --persistent-workers --prefetch-factor 4
torchrun --standalone --nproc_per_node=2 scripts/nccl_smoke.py --json
torchrun --standalone --nproc_per_node=2 scripts/ddp_fsdp_smoke.py --mode ddp --json
torchrun --standalone --nproc_per_node=2 scripts/ddp_fsdp_smoke.py --mode fsdp2 --json
```

## Install locally

### Codex

Copy this directory to your skills path as `~/.codex/skills/nvidia-cuda/`.

### OpenClaw / ClawHub-compatible agents

The repository root is already a skill package:

- `SKILL.md` at the root
- supporting files under `references/` and `agents/`

That means you can publish this repository directly as a skill package after review.

## Triggering

Use the skill by name:

```text
$nvidia-cuda optimize this H100 training loop
```

Example prompts:

- `$nvidia-cuda review this multi-GPU training stack for H200 underutilization`
- `$nvidia-cuda optimize this transformer inference path on B200`
- `$nvidia-cuda audit this dataloader, precision policy, and logging loop`

## Hardware coverage

Probe the target SM, software versions and criteria for the selected kernel. Hopper, Blackwell data-center, Blackwell workstation and Rubin have different supported operations and memory paths. The [April 2026 hardware guide](references/latest-gpu-recommendations-2026-04.md) and its planning configurations are dated snapshots.

## Sample configs

This repository now includes planning and environment examples:

- [workstation-rtx-pro6000-blackwell.env](examples/workstation-rtx-pro6000-blackwell.env)
- [b200-8gpu-torchrun.env](examples/b200-8gpu-torchrun.env)
- [dgx-b300-training.yaml](examples/dgx-b300-training.yaml)
- [h200-long-context-training.yaml](examples/h200-long-context-training.yaml)
- [gb300-serving.yaml](examples/gb300-serving.yaml)
- [l4-edge-serving.yaml](examples/l4-edge-serving.yaml)
- [runtime-support.md](references/runtime-support.md)

## Release policy

Tagged releases use semantic versioning. See [CHANGELOG.md](CHANGELOG.md) for released versions and changes in development.

## ClawHub publication note

ClawHub supports publishing skill packages from a local path via its CLI.

At the time this repository was prepared:

- the upstream ClawHub project documents `clawhub skill publish <path>`
- the ClawHub web UI also supports signed-in publication

Historical CLI example for the 0.4.0 release:

```bash
npx clawhub@latest publish . \
  --slug nvidia-cuda \
  --name "NVIDIA CUDA" \
  --version 0.4.0 \
  --changelog "Add official FA/DDP/FSDP tooling and broader scanner coverage"
```

Because community skill marketplaces can carry supply-chain risk, publish only reviewed, minimal, instruction-focused packages and inspect any scanner output before making a listing public.

## License

[MIT-0](LICENSE)
