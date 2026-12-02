from typing import Optional, Union
import torch


def is_xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def is_cuda_available() -> bool:
    return torch.cuda.is_available()


def has_accelerator() -> bool:
    return is_xpu_available() or is_cuda_available()


def resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Resolve an explicit device or pick the active accelerator (XPU -> CUDA -> CPU)."""
    if device is not None:
        return torch.device(device)
    if is_xpu_available():
        return torch.device("xpu", torch.xpu.current_device())
    if is_cuda_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def synchronize_accelerator(device: Optional[Union[str, torch.device]] = None) -> None:
    dev = resolve_device(device)
    if dev.type == "xpu" and is_xpu_available():
        torch.xpu.synchronize(dev)
    elif dev.type == "cuda" and is_cuda_available():
        torch.cuda.synchronize(dev)


def empty_accelerator_cache(device: Optional[Union[str, torch.device]] = None) -> None:
    dev = resolve_device(device)
    if dev.type == "xpu" and is_xpu_available():
        torch.xpu.empty_cache()
    elif dev.type == "cuda" and is_cuda_available():
        torch.cuda.empty_cache()


def manual_seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if is_xpu_available():
        torch.xpu.manual_seed_all(seed)
    if is_cuda_available():
        torch.cuda.manual_seed_all(seed)


def default_attn_backend() -> str:
    if is_xpu_available() or not is_cuda_available():
        return "sdpa"
    return "flash_attn"


def default_sparse_conv_backend() -> str:
    if is_xpu_available() or not is_cuda_available():
        return "open3d"
    return "flex_gemm"


# Temporary XPU workarounds for deterministic wrong output in torch.nonzero /
# torch.unique / torch.bincount on Arc Pro B70 (driver 1.14.37020+3, torch 2.13/2.14+xpu).
# All are pass-through on CUDA and CPU.

def safe_nonzero(x: torch.Tensor, *, as_tuple: bool = False):
    if x.device.type == "xpu":
        res = torch.nonzero(x.cpu(), as_tuple=as_tuple)
        if as_tuple:
            return tuple(t.to(x.device) for t in res)
        return res.to(x.device)
    return torch.nonzero(x, as_tuple=as_tuple)


def safe_argwhere(x: torch.Tensor) -> torch.Tensor:
    return safe_nonzero(x, as_tuple=False)


def safe_boolean_index(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Equivalent to x[mask] without triggering XPU boolean-mask nonzero bug."""
    if x.device.type == "xpu" or mask.device.type == "xpu":
        if mask.ndim == 1:
            idx = safe_nonzero(mask, as_tuple=False).reshape(-1)
            return x[idx]
        idx_tuple = safe_nonzero(mask, as_tuple=True)
        return x[idx_tuple]
    return x[mask]


def safe_unique(x: torch.Tensor, **kwargs):
    if x.device.type == "xpu":
        res = torch.unique(x.cpu(), **kwargs)
        if isinstance(res, tuple):
            return tuple(t.to(x.device) for t in res)
        return res.to(x.device)
    return torch.unique(x, **kwargs)


def safe_bincount(x: torch.Tensor, **kwargs) -> torch.Tensor:
    if x.device.type == "xpu":
        cpu_kwargs = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
        return torch.bincount(x.cpu(), **cpu_kwargs).to(x.device)
    return torch.bincount(x, **kwargs)
