"""
Standalone reproducer / guard tests for platform defects discovered during the
TRELLIS.2 Intel Arc Pro B70 port:

1. torch.nonzero / torch.unique / torch.bincount return deterministic wrong
   results on Arc Pro B70 (driver 1.14.37020+3, torch 2.13.0+xpu & 2.14.1+xpu).
   Workaround: trellis2.utils.device_utils.safe_{nonzero,boolean_index,unique,bincount}.

2. open3d-xpu 0.20.0 t.geometry.TriangleMesh.fill_holes() aliases buffers of
   the input mesh when no holes are filled, causing UAF if the input mesh is
   overwritten/freed before cloning.
   Workaround: keep source mesh alive until .clone() completes.
"""
import pytest
import torch

from trellis2.utils.device_utils import (
    is_xpu_available,
    safe_nonzero,
    safe_boolean_index,
    safe_unique,
    safe_bincount,
)


def test_safe_indexing_workarounds_match_cpu():
    if not is_xpu_available():
        pytest.skip("XPU not available")
    dev = torch.device("xpu:0")

    for n in (6, 17, 65, 384, 864, 1000):
        m = (torch.arange(n, device=dev) % 3 == 0)
        x = torch.arange(n, dtype=torch.int32, device=dev)
        nz = safe_nonzero(m, as_tuple=False).reshape(-1)
        assert torch.equal(nz.cpu(), torch.nonzero(m.cpu(), as_tuple=False).reshape(-1))
        sel = safe_boolean_index(x, m)
        assert torch.equal(sel.cpu(), x.cpu()[m.cpu()])

    u_in = torch.tensor([3, 1, 2, 1, 3, 0], device=dev)
    assert torch.equal(safe_unique(u_in).cpu(), torch.tensor([0, 1, 2, 3]))

    bc_in = torch.tensor([0, 1, 1, 2, 2, 2], device=dev)
    assert torch.equal(safe_bincount(bc_in).cpu(), torch.tensor([1, 2, 3]))


if __name__ == "__main__":
    # Standalone reproducer for raw torch.nonzero bug on XPU (exits nonzero if buggy)
    import sys
    dev = torch.device("xpu:0")
    m = torch.tensor([True, False, True, True, False, True], device=dev)
    got = torch.nonzero(m, as_tuple=False).reshape(-1).cpu().tolist()
    exp = [0, 2, 3, 5]
    if got != exp:
        print(f"REPRODUCED torch.nonzero XPU bug: got={got}, expected={exp}")
        sys.exit(1)
    print("PASS: raw torch.nonzero matches CPU")
    sys.exit(0)
