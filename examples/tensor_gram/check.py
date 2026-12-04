"""Check the Python and/or native CUDA Tile implementation on identical tensors."""
import argparse
import ctypes as ffi
from pathlib import Path
from statistics import median

import torch


def native_gram(library_path):
    library = ffi.CDLL(str(library_path.resolve()))
    launch = library.gram_f16
    ptr = ffi.c_void_p
    launch.argtypes = [ptr, ptr, *([ffi.c_int64] * 4), ptr]
    launch.restype = ffi.c_int

    def apply(x):
        if not x.is_cuda or x.layout != torch.strided or x.ndim != 2 or x.dtype != torch.float16:
            raise ValueError("Expected a strided rank-2 CUDA float16 tensor")
        if x.requires_grad:
            raise ValueError("This example implements forward only")
        rows, depth = x.shape
        if (rows + 31) // 32 > 65535:
            raise ValueError("Output exceeds the example's CUDA grid.y limit")
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream(x.device)
            out = x.new_empty((rows, rows), dtype=torch.float32)
            status = launch(x.data_ptr(), out.data_ptr(), rows, depth, *x.stride(), stream.cuda_stream)
            if status:
                raise RuntimeError(f"gram_f16 returned CUDA status {status}")
            x.record_stream(stream)
            return out

    return apply


def cases():
    rng = torch.Generator().manual_seed(123)
    for rows, depth in [(64, 64), (33, 65), (1, 3), (0, 19), (7, 0)]:
        # Slice on-device to retain the original strides and nonzero storage offset.
        base = torch.randn(rows + 2, 2 * depth + 3, generator=rng).half().cuda()
        view = base[1:rows + 1, 1:2 * depth + 1:2]
        yield "packed", view.contiguous()
        yield "slice", view
        yield "transpose", view.T
    base = torch.randn(1, 19, generator=rng).half().cuda()
    yield "broadcast", base.expand(7, 19)


def bench(implementations):
    # Each CUDA-event sample averages 20 host-dispatched calls on one stream.
    names = list(implementations)
    for rows, depth in [(128, 128), (1024, 512)]:
        x = torch.randn((rows, depth), device="cuda", dtype=torch.float16)
        host = x.cpu().double()
        expected = (host @ host.T).float()
        for apply in implementations.values():
            torch.testing.assert_close(apply(x).cpu(), expected, rtol=5e-4, atol=2e-3)
            for _ in range(10):
                apply(x)
        samples = {name: [] for name in names}
        for trial in range(9):
            offset = trial % len(names)
            for name in names[offset:] + names[:offset]:
                apply = implementations[name]
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20):
                    apply(x)
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end) / 20)
        for name, times in samples.items():
            print(f"{name} rows={rows} depth={depth} median_ms={median(times):.5f} "
                  f"min_ms={min(times):.5f} max_ms={max(times):.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp", type=Path, help="Path to the compiled gram shared library")
    parser.add_argument("--python", action="store_true", help="Check the cuTile Python kernel")
    parser.add_argument("--bench", action="store_true", help="Compare warm timings with torch.mm")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.exit(2, "A visible NVIDIA GPU is required.\n")
    implementations = {}
    if args.cpp:
        implementations["cpp"] = native_gram(args.cpp)
    if args.python or not args.cpp:
        from gram import gram
        implementations["python"] = gram

    # Produce inputs, launch and consume results on the same non-default stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        count = 0
        for layout, x in cases():
            host = x.cpu().double()
            expected = (host @ host.T).float()
            for name, apply in implementations.items():
                result = apply(x)
                assert result.device == x.device and result.is_contiguous()
                torch.testing.assert_close(
                    result.cpu(), expected, atol=2e-4, rtol=2e-4,
                    msg=lambda message: f"{name} {layout} {tuple(x.shape)}: {message}",
                )
            count += 1
        print(f"PASS {count} inputs per implementation ({', '.join(implementations)})", flush=True)
        if args.bench:
            torch.manual_seed(123)
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = False
            bench({"torch.mm": lambda x: torch.mm(x, x.T, out_dtype=torch.float32), **implementations})


if __name__ == "__main__":
    main()
