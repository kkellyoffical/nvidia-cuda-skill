#!/usr/bin/env python3
"""Probe a CUDA training environment and print actionable facts."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from typing import Any

try:
    import torch
except (ImportError, OSError) as exc:
    torch = None
    torch_import_error = str(exc)
else:
    torch_import_error = None


ENV_KEYS = [
    "CUDA_VISIBLE_DEVICES",
    "CUDA_LAUNCH_BLOCKING",
    "PYTORCH_ALLOC_CONF",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT",
    "TORCH_NCCL_USE_COMM_NONBLOCKING",
    "NCCL_DEBUG",
    "NCCL_DEBUG_SUBSYS",
    "NCCL_SOCKET_IFNAME",
]


def gib(value: int) -> float:
    return round(value / (1024 ** 3), 2)


def collect_devices() -> list[dict[str, Any]]:
    devices = []
    if torch is None or not torch.cuda.is_available():
        return devices

    for index in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "name": prop.name,
                "compute_capability": f"{prop.major}.{prop.minor}",
                "total_memory_gib": gib(prop.total_memory),
                "multi_processor_count": prop.multi_processor_count,
            }
        )
    return devices


def collect_recommendations(devices: list[dict[str, Any]]) -> list[str]:
    recommendations: list[str] = []
    count = len(devices)

    if torch is None:
        return ["For native CUDA, inspect the nvidia-smi GPU inventory and the selected nvcc."]
    if count == 0:
        recommendations.append("No CUDA device is visible to PyTorch here. Compare driver visibility, build and device mask.")
        return recommendations

    recommendations.append("Match each candidate kernel to the reported SM, tensor contract and installed library.")
    if count > 1:
        recommendations.append("Use torchrun with one process per GPU and NCCL for distributed CUDA workloads.")
    recommendations.append("For a training job with CPU launch gaps, inspect the input and transfer timelines.")
    recommendations.append("Measure with warmup plus synchronized timings before claiming performance wins.")
    return recommendations


def run_tool(executable: str, *args: str) -> dict[str, Any]:
    path = shutil.which(executable)
    if path is None:
        return {"path": None, "output": None}
    try:
        proc = subprocess.run([path, *args], capture_output=True, text=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"path": path, "error": str(exc)}
    return {"path": path, "exit_code": proc.returncode, "output": (proc.stdout + proc.stderr).strip()}


def build_report(nvcc: str = "nvcc") -> dict[str, Any]:
    devices = collect_devices()
    packages = {}
    for name in ("cuda-toolkit", "cuda-core", "cuda-bindings", "cuda-tile", "triton",
                 "nvidia-cutlass-dsl", "nvidia-cublas", "nvidia-cublas-cu12", "tensorrt"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    cudnn_version = cudnn_error = None
    if torch is not None:
        try:
            cudnn_version = torch.backends.cudnn.version()
        except RuntimeError as exc:
            cudnn_error = str(exc)
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "nvidia_smi": run_tool("nvidia-smi", "--version"),
        "nvidia_smi_gpu_query": run_tool("nvidia-smi", "--query-gpu=index,name,driver_version,compute_cap,memory.total", "--format=csv"),
        "nvcc": run_tool(nvcc, "--version"),
        "packages": packages,
        "torch_import_error": torch_import_error,
        "torch_version": torch.__version__ if torch is not None else None,
        "torch_cuda_version": torch.version.cuda if torch is not None else None,
        "cuda_available": torch.cuda.is_available() if torch is not None else None,
        "device_count": len(devices),
        "cudnn_available": torch.backends.cudnn.is_available() if torch is not None else None,
        "cudnn_version": cudnn_version,
        "cudnn_error": cudnn_error,
        "devices": devices,
        "env": {key: os.environ.get(key) for key in ENV_KEYS if os.environ.get(key) is not None},
        "recommendations": collect_recommendations(devices),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    parser.add_argument("--nvcc", default="nvcc", help="Compiler to probe (default: nvcc on PATH)")
    args = parser.parse_args()

    report = build_report(args.nvcc)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    print(f"Python: {report['python']}")
    print(f"Platform: {report['platform']}")
    for name in ("nvidia_smi", "nvidia_smi_gpu_query", "nvcc"):
        info = report[name]
        print(f"{name}: {info['path']} | {info.get('error') or info.get('output')}")
    print(f"PyTorch: {report['torch_version']} (build CUDA {report['torch_cuda_version']})")
    if report["torch_import_error"]:
        print(report["torch_import_error"])
    print(f"CUDA available: {report['cuda_available']}")
    print(f"cuDNN: available={report['cudnn_available']} version={report['cudnn_version']}")
    if report["cudnn_error"]:
        print(report["cudnn_error"])
    print(f"Device count: {report['device_count']}")
    for device in report["devices"]:
        print(
            f"- GPU {device['index']}: {device['name']} | cc={device['compute_capability']} | "
            f"mem={device['total_memory_gib']} GiB | sm={device['multi_processor_count']}"
        )
    if report["env"]:
        print("Selected env vars:")
        for key, value in report["env"].items():
            print(f"- {key}={value}")
    print("Recommendations:")
    for item in report["recommendations"]:
        print(f"- {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
