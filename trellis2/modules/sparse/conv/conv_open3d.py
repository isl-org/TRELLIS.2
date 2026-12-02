import math
import torch
import torch.nn as nn
import open3d.ml.torch.ops as o3d_ops
from .. import SparseTensor
from ....utils.open3d_utils import Open3DSparseHashMap


def _build_submanifold_neighbor_cache(coords: torch.Tensor, kernel_size, dilation):
    """
    Build CSR neighbor lists for Open3D SparseConv3d (submanifold, stride=1) using
    Open3D SYCL/CPU HashMap.

    Convention matches PyTorch F.conv3d / flex_gemm:
      out[p] = sum_{kd, kh, kw} W[kd, kh, kw] @ inp[p + (kd - Kd//2, kh - Kh//2, kw - Kw//2) * dilation]
    """
    device = coords.device
    N = coords.shape[0]
    Kd, Kh, Kw = kernel_size
    dd, dh, dw = dilation

    hmap = Open3DSparseHashMap(coords)

    # Generate all Kd*Kh*Kw offsets in row-major (kd, kh, kw) order
    offsets = []
    for kd in range(Kd):
        for kh in range(Kh):
            for kw in range(Kw):
                offsets.append([0, (kd - Kd // 2) * dd, (kh - Kh // 2) * dh, (kw - Kw // 2) * dw])
    K = len(offsets)
    if N == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.uint8, device=device),
            torch.zeros((1,), dtype=torch.int64, device=device),
        )
    offsets_t = torch.tensor(offsets, dtype=torch.int32, device=device)  # [K, 4]

    from ....utils.device_utils import safe_nonzero

    # Chunk over output points to bound peak VRAM on high-res (1024+) sparse grids
    chunk_size = 262144
    counts_list = []
    nbr_idx_list = []
    kidx_list = []

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        n_c = end - start
        # Layout: [n_c, K, 4] so neighbors for each output point are contiguous
        q = (coords[start:end].unsqueeze(1) + offsets_t.unsqueeze(0)).reshape(-1, 4)
        nbr_c, found_c = hmap.lookup(q)
        del q
        counts_list.append(found_c.view(n_c, K).sum(dim=1, dtype=torch.int64))
        valid_pos = safe_nonzero(found_c, as_tuple=False).reshape(-1)
        nbr_idx_list.append(nbr_c[valid_pos].to(torch.int32))
        kidx_list.append((valid_pos % K).to(torch.uint8))
        del nbr_c, found_c, valid_pos

    counts = torch.cat(counts_list, dim=0) if len(counts_list) > 1 else counts_list[0]
    row_splits = torch.zeros(N + 1, dtype=torch.int64, device=device)
    row_splits[1:] = torch.cumsum(counts, dim=0)
    neighbors_index = (torch.cat(nbr_idx_list, dim=0) if len(nbr_idx_list) > 1 else nbr_idx_list[0]).contiguous()
    neighbors_kernel_index = (torch.cat(kidx_list, dim=0) if len(kidx_list) > 1 else kidx_list[0]).contiguous()

    return neighbors_index, neighbors_kernel_index, row_splits


def sparse_conv3d_init(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None):
    assert stride == 1 and (padding is None), (
        'Currently open3d backend only supports submanifold sparse convolution (stride=1, padding=None)'
    )

    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = tuple(kernel_size) if isinstance(kernel_size, (list, tuple)) else (kernel_size,) * 3
    self.stride = tuple(stride) if isinstance(stride, (list, tuple)) else (stride,) * 3
    self.dilation = tuple(dilation) if isinstance(dilation, (list, tuple)) else (dilation,) * 3

    # Keep exact parameter shape (Co, Kd, Kh, Kw, Ci) matching flex_gemm checkpoints
    self.weight = nn.Parameter(torch.empty((out_channels, in_channels, *self.kernel_size)))
    if bias:
        self.bias = nn.Parameter(torch.empty(out_channels))
    else:
        self.register_parameter("bias", None)

    torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
    if self.bias is not None:
        fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
        if fan_in != 0:
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    self.weight = nn.Parameter(self.weight.permute(0, 2, 3, 4, 1).contiguous())


def sparse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    Co, Kd, Kh, Kw, Ci = self.weight.shape
    neighbor_cache_key = f'Open3D_SubMConv3d_neighbor_cache_{Kd}x{Kh}x{Kw}_dilation{self.dilation}'
    neighbor_cache = x.get_spatial_cache(neighbor_cache_key)
    if neighbor_cache is None:
        neighbor_cache = _build_submanifold_neighbor_cache(x.coords, (Kd, Kh, Kw), self.dilation)
        x.register_spatial_cache(neighbor_cache_key, neighbor_cache)

    neighbors_index, neighbors_kernel_index, neighbors_row_splits = neighbor_cache

    orig_dtype = x.feats.dtype
    device = x.feats.device

    # Open3D SparseConvSYCL currently dispatches float32; cast at boundary and restore orig_dtype
    feats_f32 = x.feats.float().contiguous()
    filters_f32 = self.weight.permute(1, 2, 3, 4, 0).reshape(-1, Ci, Co).float().contiguous()
    empty_f32 = torch.empty((0,), dtype=torch.float32, device=device)

    out_f32 = o3d_ops.sparse_conv(
        filters=filters_f32,
        inp_features=feats_f32,
        inp_importance=empty_f32,
        neighbors_index=neighbors_index,
        neighbors_kernel_index=neighbors_kernel_index,
        neighbors_importance=empty_f32,
        neighbors_row_splits=neighbors_row_splits,
        normalize=False,
        max_temp_mem_MB=64,
        allow_tf32=False,
    )

    if self.bias is not None:
        out_f32 = out_f32 + self.bias.float()

    return x.replace(out_f32.to(orig_dtype))


def sparse_inverse_conv3d_init(self, *args, **kwargs):
    raise NotImplementedError('SparseInverseConv3d with open3d backend is not implemented')


def sparse_inverse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    raise NotImplementedError('SparseInverseConv3d with open3d backend is not implemented')
