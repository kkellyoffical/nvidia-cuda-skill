# One tensor operator in CUDA C++ and Python

For a rank-2 FP16 input `X[M,K]`, compute `G[i,j] = sum_k X[i,k] * X[j,k]`. Both implementations accumulate in FP32 and produce a fresh packed FP32 result on the input device. The tile is 32×32. Masked loads zero-pad the K tail and partial-row stores are clipped. A nonnegative element stride may describe a transpose, slice or read-only broadcast. Zero rows produce an empty result and zero depth yields zeros. This is a forward-only example. Callers needing autograd can compose native PyTorch operators or register and test a backward rule.

## Native C++ on Linux

Use a Tile-capable NVCC and a target supported by the installed toolkit and driver. The commands below target H100/H200 SM90 and were tested with Toolkit 13.5. Run from the skill root.

```bash
nvcc -enable-tile -std=c++20 -O2 -arch=sm_90 examples/tensor_gram/gram.cu examples/tensor_gram/check_cpp.cpp -o /tmp/check_gram
/tmp/check_gram
nvcc -enable-tile -std=c++20 -O2 -arch=sm_90 -Xcompiler=-fPIC -shared examples/tensor_gram/gram.cu -o /tmp/libgram.so
```

A native caller can include [gram.h](gram.h) and link [gram.cu](gram.cu). Pass the first logical element, both strides in elements, an output allocation and the consuming stream. [check_cpp.cpp](check_cpp.cpp) gives a standalone caller with a padded input and a non-default stream. No framework is required for the native program.

## Python and cross-language validation

Use a CUDA-enabled PyTorch interpreter, [cuTile Python](https://docs.nvidia.com/cuda/cutile-python/quickstart.html) and a matching Tile compiler toolchain. If torch pins a different CUDA distribution, put the compiler in a separate environment and point `CUDA_HOME` at that toolkit root for this run. The native-only cross-check uses torch and the shared library. The Python kernel uses `cuda.tile` directly.

One reproducible Linux setup, from a Python 3.13 interpreter that already has the CUDA PyTorch wheel:

```bash
python -m venv /tmp/gram-compiler
/tmp/gram-compiler/bin/python -m pip install 'cuda-toolkit[nvcc,nvvm,cudart,cccl,tileiras]==13.5.0'
python -m venv --system-site-packages /tmp/gram-runner
/tmp/gram-runner/bin/python -m pip install 'cuda-tile==1.8.1'
export CUDA_HOME="$(/tmp/gram-compiler/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')"
export PATH="/tmp/gram-runner/bin:$CUDA_HOME/bin:$PATH"
```

Then run the native build commands above and the required checks below from the same shell. The two environment variables select the test compiler and interpreter for that shell session.

```bash
python examples/tensor_gram/check.py --python
python examples/tensor_gram/check.py --cpp /tmp/libgram.so --python --bench
compute-sanitizer --tool memcheck --error-exitcode 3 python examples/tensor_gram/check.py --cpp /tmp/libgram.so --python
```

The [checker](check.py) evaluates each implementation against CPU FP64 on the same inputs and non-default CUDA stream. It uses packed, sliced, transposed, zero-stride, odd and empty cases. For a device-only baseline [gram.py](gram.py) can be compared to `torch.mm(x, x.T, out_dtype=torch.float32)` on CUDA PyTorch builds supporting this argument. The optional benchmark checks numerical error at the measured shapes, warms each candidate for 10 calls and rotates candidate order across nine CUDA-event intervals of 20 calls per candidate, and reports the median and range of the interval means. The PyTorch baseline disables reduced-precision FP16 reduction and, when available, FP16 accumulation. Inputs are reused and each call creates its output. Report the GPU and SM, toolkit, driver, tensor shape and timing scope alongside any measurement.
