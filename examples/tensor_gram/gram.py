"""Forward-only FP16 Gram matrix with FP32 accumulation and output."""
import cuda.tile as ct
import torch


@ct.kernel
def _gram(x, out):
    i, j = ct.bid(0), ct.bid(1)
    tiles = x.tiled_view((32, 32), padding_mode=ct.PaddingMode.ZERO)
    total = ct.zeros((32, 32), ct.float32)
    for k in range(tiles.num_tiles(1)):
        left, right = tiles.load((i, k)), tiles.load((j, k))
        total = ct.mma(left, ct.transpose(right), total)
    ct.store(out, (i, j), total)


def gram(x):
    """Compute x @ x.T for one rank-2 strided CUDA tensor. Output is fresh and packed."""
    if not x.is_cuda or x.layout != torch.strided or x.ndim != 2 or x.dtype != torch.float16:
        raise ValueError("Expected a strided rank-2 CUDA float16 tensor")
    if x.requires_grad:
        raise ValueError("This example implements forward only")
    rows, depth = x.shape
    blocks = (rows + 31) // 32
    if blocks > 65535:
        raise ValueError("Output exceeds the example's CUDA grid.y limit")
    with torch.cuda.device(x.device):
        if rows == 0 or depth == 0:
            return x.new_zeros((rows, rows), dtype=torch.float32)
        out = x.new_empty((rows, rows), dtype=torch.float32)
        stream = torch.cuda.current_stream(x.device)
        ct.launch(stream, (blocks, blocks), _gram, (x, out))
        x.record_stream(stream)
        return out
