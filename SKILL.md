---
name: nvidia-cuda
description: Implement, review, and benchmark CUDA C++ and Python operators on NVIDIA GPUs, including tensor layouts, Tensor Core kernels, PyTorch integration, training, inference, and multi-GPU performance.
---

# NVIDIA CUDA

Start from the actual operation, its numerical contract and a supported library baseline. Choose an implementation that satisfies the caller's interface. Use a custom kernel when it enables an operation or improves a measured workload.

## Select the relevant reference

| Task | Read or run |
| --- | --- |
| Investigate a CUDA, toolchain, wheel or architecture mismatch | [Runtime and compatibility](references/runtime-support.md). Run [cuda_env_probe.py](scripts/cuda_env_probe.py) with the job's interpreter and device mask. |
| Implement a C++ or Python operator, integrate with PyTorch, or deploy through TensorRT | [Operator development](references/operators.md). The [paired tensor example](examples/tensor_gram/README.md) implements the same mixed-precision Gram matrix in CUDA Tile C++ and cuTile Python. |
| Select kernels for GEMM, contractions, reductions, attention, convolution, sparse or MoE workloads | [Operator selection and research](references/operator-research.md). Match the study's GPU, shape, dtype, phase and baseline before trying its algorithm. |
| Diagnose training, serving, memory, communication or data movement | [Workload guidance and official references](references/official-notes.md). Use its targeted benchmarks after identifying a plausible bottleneck. |
| Review a proposed hardware configuration | The [April 2026 hardware notes](references/latest-gpu-recommendations-2026-04.md) are historical. Verify current product support, memory, topology and workload measurements before making a present-day recommendation. |

## Establish a baseline

1. Record the exact GPU/SM, driver, framework build, active compiler and component versions used by this process. A driver capability, a wheel build tag and a compiler version answer different questions.
2. Identify the tensor equation, shapes and their frequency, strides and storage offset, precision of inputs/accumulator/output, aliasing, stream and gradient requirements. For a service, include batching, prefill/decode mix and the latency target.
3. Keep a simple mathematical reference and a competitive production baseline. For example, use CPU FP64 on small inputs for accuracy, then time cuBLASLt or PyTorch on the target GPU at the same precision. Keep conversion, permutation, workspace, plan creation and JIT costs visible.
4. Match evidence to the problem. Use a system timeline for launch gaps, H2D and collectives. Use kernel counters for achieved bandwidth, Tensor Core issue, spills or stalls in the isolated kernel. A source scan can locate suspicious calls; a trace can establish their cost.

## Verify the chosen path

- Exercise the caller's normal entry point. Include tile tails, singleton/empty dimensions, supported noncontiguous inputs, a non-default stream and gradients if promised. Check the output metadata and numerical error. Decide tolerances from precision, reduction length and acceptable application error.
- For a named backend, verify eligibility, force it when comparing candidates, and surface a failed dispatch. For automatic selection, record the observed implementation from a trace when making a backend-specific claim.
- Separate build, autotune, first call and warm execution. Time work on the executing stream with CUDA events. For a whole request, synchronize/join all participating streams at measurement boundaries and use wall time. Record shape/dtype, warmup, iterations, timing scope, dispersion and baseline.
- Report what ran, on which machine, with which command, and what changed. Identify results taken from vendor documentation or a paper separately from measurements on the target workload.
