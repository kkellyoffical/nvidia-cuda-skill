#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Computes out = x @ x.T for FP16 x[rows,depth] on the current device.
// Supply the address of the first logical element and nonnegative element strides.
// out is fresh, packed FP32 storage. Keep buffers alive until stream completes.
// The example supports up to 65535 tiles of 32 rows along the second grid axis.
extern "C" cudaError_t gram_f16(const __half* x, float* out, std::int64_t rows,
                                std::int64_t depth, std::int64_t row_stride,
                                std::int64_t col_stride, cudaStream_t stream);
