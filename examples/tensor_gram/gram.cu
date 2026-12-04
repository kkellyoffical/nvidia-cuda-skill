#include "gram.h"
#include <cuda_tile.h>

namespace ct = cuda::tiles;
using Index = std::int64_t;
using Extents = ct::extents<Index, ct::dynamic_extent, ct::dynamic_extent>;
using Strides = ct::strides<Index, ct::dynamic_stride, ct::dynamic_stride>;

constexpr int tile_size = 32;
using Square = ct::shape<tile_size, tile_size>;

__tile_global__ void gram_kernel(const __half* x, float* out, Index rows, Index depth,
                                 Index row_stride, Index col_stride) {
    auto layout = ct::layout_strided_mapping{Extents{rows, depth}, Strides{row_stride, col_stride}};
    auto input = ct::partition_view{ct::tensor_span{x, layout}, Square{}};
    auto output = ct::partition_view{ct::tensor_span{out, Extents{rows, rows}}, Square{}};
    auto [i, j, unused] = ct::bid();
    auto sum = ct::zeros<ct::tile<float, Square>>();
    for (Index k = 0; k < 1 + (depth - 1) / tile_size; ++k) {
        auto lhs = input.load_masked(i, k);
        auto rhs = input.load_masked(j, k);
        sum = ct::mma(lhs, ct::transpose(rhs), sum);
    }
    output.store_masked(sum, i, j);
}

extern "C" cudaError_t gram_f16(const __half* x, float* out, Index rows, Index depth,
                                Index row_stride, Index col_stride, cudaStream_t stream) {
    if (rows < 0 || depth < 0 || row_stride < 0 || col_stride < 0)
        return cudaErrorInvalidValue;
    if (rows == 0) return cudaSuccess;
    const auto tiles = 1 + (rows - 1) / tile_size;
    if (!out || tiles > 65535) return cudaErrorInvalidValue;
    if (depth == 0)
        return cudaMemsetAsync(out, 0, sizeof(float) * rows * rows, stream);
    if (!x) return cudaErrorInvalidValue;
    dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(tiles));
    gram_kernel<<<grid, 1, 0, stream>>>(x, out, rows, depth, row_stride, col_stride);
    return cudaGetLastError();
}
