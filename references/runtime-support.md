# Runtime and compatibility

## Identify the stack in use

Run these from the skill root in the environment that actually launches the job. The probe works with Python 3.10+ and can report driver/compiler information even when PyTorch is absent.

```bash
python scripts/cuda_env_probe.py --json
nvidia-smi --query-gpu=index,name,driver_version,compute_cap,memory.total --format=csv
nvcc --version
```

For a compiler outside PATH, pass its path to the probe with `--nvcc`. The driver/NVML report describes host visibility and the upper CUDA driver API level. `nvcc` identifies an offline compiler. `torch.version.cuda` identifies the framework build. Python distribution versions describe installed packages. To settle library selection, query the library handle/version in the job or inspect its loaded shared objects after it executes that operator. Record which virtual environment, container and visible device the result came from.

## Compatibility decisions

| Situation | Action |
| --- | --- |
| A wheel runs operations but a custom extension fails to build | Inspect the wheel's build CUDA, the extension's selected toolkit, supported host compiler and ABI. A runtime wheel can work without the development headers or an nvcc on PATH. Keep build tools in a separate environment if upgrading them would replace pinned wheel dependencies. |
| A 13.x application targets an older driver | R580 is the 13.x minor-compatibility floor for eligible applications. New 13.5 features and newly enabled platforms require supporting R620+ drivers. Newer PTX can exceed the driver's JIT support. Build a native cubin for the deployment SM when relying on minor compatibility and test the actual call. |
| A binary needs to run across different GPUs | Build a fat binary with the required native targets and, where the driver supports it, a suitable generic PTX fallback. An architecture-specific target such as `sm_90a` has its own compatibility rules. A family-specific `f` target is limited to its documented compatible family. Keep a generic library or SIMT route for other devices. |
| Porting old devices to Toolkit 13 | Offline compilation support below SM75 was removed in 13.0. If a supported deployment includes such devices, retain a compatible 12.x build lane and check the individual library's device support. |
| Selecting Tensor Core specializations | Record the numeric SM. H100/H200 are SM90, B200 is SM100, B300 is SM103, RTX 50-series/RTX PRO 6000 Blackwell are SM120, and Rubin support in 13.5 includes SM107. Verify the exact instruction, operand layout, scale format, library build and driver for the chosen device. |

Sources for these decisions are the [Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive), [release notes and driver table](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/), [minor compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html), [GPU compute capabilities](https://developer.nvidia.com/cuda/gpus), and [architecture/family target rules](https://developer.nvidia.com/blog/nvidia-blackwell-and-nvidia-cuda-12-9-introduce-family-specific-architecture-features/).

## CUDA Tile milestones checked on 2026-12-04

| Toolkit | Change that affects operator development |
| --- | --- |
| 13.1 | First CUDA Tile release. Python frontend over Tile IR, initially for supported Blackwell GPUs. |
| 13.2 | Tile support extended to Ampere/Ada targets. Hopper SM90 first appears in the 13.3 Tile toolchain. |
| 13.3 | CUDA Tile C++ and Hopper Tile support. Use `nvcc -enable-tile -std=c++20` with an explicit supported SM for `cuda_tile.h`. The default SM75 target does not emit a tile kernel. |
| 13.4 | Python Tile adds opt-in unchecked accesses and programmatic dependent launch. Keep boundary checks for ragged or unproven dimensions. Rubin support started as developer preview in the 13.4.0 preview. |
| 13.5.0 | Released November 2026 with Rubin GA. Tile C++ adds block-scaled MMA and masked atomics. Tile IR adds multicast operations on specified GPUs/fabrics. Python foreign calls via tile libraries are a **separate preview**. Check Python frontend releases independently, including 1.8.1 on November 12. |

Use versioned documentation linked by the [Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive), [13.3 announcement](https://developer.nvidia.com/blog/nvidia-cuda-13-3-enhances-gpu-development-with-tile-programming-in-c-compiler-autotuning-and-python-updates/), [13.5 announcement](https://developer.nvidia.com/blog/nvidia-cuda-13-5-brings-nvidia-vera-rubin-ga-support/), [NVCC Tile compilation guide](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#tile-compilation-in-cuda), and [cuTile Python release notes](https://docs.nvidia.com/cuda/cutile-python/generated/release_notes.html). On a later review check the archive, then the relevant component's **new, known and resolved** issues for the exact release.

## Dependencies by route

- C++ SIMT or library client: the matching toolkit, headers, host compiler and requested library. Tile C++ additionally needs the Tile compiler components. Test a small real launch.
- Python framework: the installed CUDA-enabled torch for training/attention benchmarks. The paired Python tile example also uses `cuda-tile` and a compatible `tileiras`, `ptxas` and NVVM of matching major.minor. cuTile Python 1.8.x needs Python 3.11+. Tools can be installed independently from the runtime environment. [cuTile quickstart](https://docs.nvidia.com/cuda/cutile-python/quickstart.html)
- Distributed smoke tests: torchrun, a working NCCL backend and visible devices per rank. The original `--mode fsdp` exercises the FSDP1 wrapper. Use `--mode fsdp2` for composable `fully_shard`.
