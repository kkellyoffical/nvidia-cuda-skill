#include "gram.h"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
auto device_buffer(std::size_t elements) {
    T* data = nullptr;
    check(cudaMalloc(&data, sizeof(T) * elements));
    return std::unique_ptr<T, decltype(&cudaFree)>(data, cudaFree);
}

int main() try {
    constexpr int rows = 35, depth = 51, pitch = depth + 4;
    std::vector<__half> host(rows * pitch);
    std::vector<float> result(rows * rows);
    for (int i = 0; i < rows; ++i) {
        for (int k = 0; k < depth; ++k) {
            host[i * pitch + 1 + k] = __float2half(((i * 7 + k * 3) % 17 - 8) / 8.f);
        }
    }
    cudaStream_t raw_stream;
    check(cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking));
    std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> stream(raw_stream, cudaStreamDestroy);
    auto input = device_buffer<__half>(host.size());
    auto output = device_buffer<float>(result.size());
    check(cudaMemcpyAsync(input.get(), host.data(), sizeof(__half) * host.size(),
                          cudaMemcpyHostToDevice, stream.get()));
    check(gram_f16(input.get() + 1, output.get(), rows, depth, pitch, 1, stream.get()));
    check(cudaMemcpyAsync(result.data(), output.get(), sizeof(float) * result.size(),
                          cudaMemcpyDeviceToHost, stream.get()));
    check(cudaStreamSynchronize(stream.get()));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < rows; ++j) {
            double ref = 0;
            for (int k = 0; k < depth; ++k)
                ref += double(__half2float(host[i * pitch + 1 + k])) * __half2float(host[j * pitch + 1 + k]);
            // These small dyadic products and their sums are exactly representable in FP32.
            if (result[i * rows + j] != ref) throw std::runtime_error("Gram matrix mismatch");
        }
    }
    std::puts("PASS native C++: 35x51 padded input, FP64 reference");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
