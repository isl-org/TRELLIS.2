#!/usr/bin/env python3
"""Preflight check for TRELLIS.2 Intel XPU inference."""
import netrc
import os
import sys


def get_hf_token_from_netrc():
    for path in (os.path.expanduser("~/.netrc"),):
        if os.path.exists(path):
            try:
                auth = netrc.netrc(path).authenticators("huggingface.co")
                if auth:
                    return auth[2]
            except Exception as e:
                print(f"[WARN] Could not parse {path}: {e}")
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def main():
    ok = True
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 1. Local assets
    for rel in ("assets/example_image/T.png", "assets/hdri/forest.exr"):
        p = os.path.join(root, rel)
        if os.path.exists(p):
            print(f"[OK] Asset found: {rel}")
        else:
            print(f"[FAIL] Missing local asset: {p}")
            ok = False

    # 2. PyTorch XPU & Open3D SYCL / ML ops
    import torch
    import open3d as o3d
    import open3d.ml.torch as ml3d
    import o_voxel

    print(f"[OK] torch={torch.__version__} xpu_avail={torch.xpu.is_available()}")
    if not torch.xpu.is_available():
        print("[FAIL] torch.xpu is not available")
        ok = False
    else:
        free_b, total_b = torch.xpu.mem_get_info(0)
        print(f"[OK] device={torch.xpu.get_device_name(0)} free={free_b/1024**3:.2f}GiB / total={total_b/1024**3:.2f}GiB")

    print(f"[OK] open3d={o3d.__version__} sycl_avail={o3d.core.sycl.is_available()} ml_loaded={ml3d._loaded}")
    if not (o3d.core.sycl.is_available() and ml3d._loaded):
        print("[FAIL] Open3D SYCL or PyTorch ML ops not loaded")
        ok = False

    print(f"[OK] o_voxel imported from {o_voxel.__file__}")

    # 3. HF token check (from ~/.netrc or env)
    token = get_hf_token_from_netrc()
    if token:
        print(f"[OK] Hugging Face token found (len={len(token)})")
    else:
        print("[WARN] No HF token found in ~/.netrc or HF_TOKEN env var")

    # 4. HF cache check
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    for repo in (
        "microsoft/TRELLIS.2-4B",
        "ZhengPeng7/BiRefNet",
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
    ):
        folder = os.path.join(cache_dir, "models--" + repo.replace("/", "--"))
        state = "CACHED" if os.path.exists(folder) else "NOT CACHED"
        print(f"[INFO] {repo}: {state}")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
