from setuptools import setup
from torch.utils.cpp_extension import CppExtension, CUDAExtension, BuildExtension, IS_HIP_EXTENSION
import os
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
BUILD_TARGET = os.environ.get("BUILD_TARGET", "auto")
FORCE_CUDA = os.environ.get("FORCE_CUDA", "")

if BUILD_TARGET == "cpu" or FORCE_CUDA == "0":
    USE_CUDA = False
    IS_HIP = False
elif BUILD_TARGET == "auto":
    USE_CUDA = torch.cuda.is_available() or IS_HIP_EXTENSION
    IS_HIP = IS_HIP_EXTENSION
elif BUILD_TARGET == "cuda":
    USE_CUDA = True
    IS_HIP = False
elif BUILD_TARGET == "rocm":
    USE_CUDA = True
    IS_HIP = True
else:
    USE_CUDA = False
    IS_HIP = False

if not IS_HIP:
    cc_flag = []
else:
    archs = os.getenv("GPU_ARCHS", "native").split(";")
    cc_flag = [f"--offload-arch={arch}" for arch in archs]

HAS_EIGEN = os.path.exists(os.path.join(ROOT, "third_party/eigen/Eigen/Dense"))

if USE_CUDA:
    ext_modules = [CUDAExtension(
        name="o_voxel._C",
        sources=[
            # Hashmap functions
            "src/hash/hash.cu",
            # Convert functions
            "src/convert/flexible_dual_grid.cpp",
            "src/convert/volumetic_attr.cpp",
            ## Serialization functions
            "src/serialize/api.cu",
            "src/serialize/hilbert.cu",
            "src/serialize/z_order.cu",
            # IO functions
            "src/io/svo.cpp",
            "src/io/filter_parent.cpp",
            "src/io/filter_neighbor.cpp",
            # Rasterization functions
            "src/rasterize/rasterize.cu",
            # main
            "src/ext.cpp",
        ],
        include_dirs=[
            os.path.join(ROOT, "third_party/eigen"),
        ],
        define_macros=[("OVOXEL_WITH_CUDA", "1")],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++17"],
            "nvcc": ["-O3", "-std=c++17"] + cc_flag,
        },
    )]
elif HAS_EIGEN:
    ext_modules = [CppExtension(
        name="o_voxel._C",
        sources=[
            # Convert functions (CPU)
            "src/convert/flexible_dual_grid.cpp",
            "src/convert/volumetic_attr.cpp",
            # IO functions (CPU)
            "src/io/svo.cpp",
            "src/io/filter_parent.cpp",
            "src/io/filter_neighbor.cpp",
            # main
            "src/ext.cpp",
        ],
        include_dirs=[
            os.path.join(ROOT, "third_party/eigen"),
        ],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++17"],
        },
    )]
else:
    ext_modules = []

setup(
    name="o_voxel",
    packages=[
        'o_voxel',
        'o_voxel.convert',
        'o_voxel.io',
    ],
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExtension} if ext_modules else {},
)
