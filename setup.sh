# Read Arguments
TEMP=`getopt -o h --long help,new-env,basic,flash-attn,cumesh,o-voxel,flexgemm,nvdiffrast,nvdiffrec -n 'setup.sh' -- "$@"`

eval set -- "$TEMP"

HELP=false
NEW_ENV=false
BASIC=false
FLASHATTN=false
CUMESH=false
OVOXEL=false
FLEXGEMM=false
NVDIFFRAST=false
NVDIFFREC=false
ERROR=false


if [ "$#" -eq 1 ] ; then
    HELP=true
fi

while true ; do
    case "$1" in
        -h|--help) HELP=true ; shift ;;
        --new-env) NEW_ENV=true ; shift ;;
        --basic) BASIC=true ; shift ;;
        --flash-attn) FLASHATTN=true ; shift ;;
        --cumesh) CUMESH=true ; shift ;;
        --o-voxel) OVOXEL=true ; shift ;;
        --flexgemm) FLEXGEMM=true ; shift ;;
        --nvdiffrast) NVDIFFRAST=true ; shift ;;
        --nvdiffrec) NVDIFFREC=true ; shift ;;
        --) shift ; break ;;
        *) ERROR=true ; break ;;
    esac
done

if [ "$ERROR" = true ] ; then
    echo "Error: Invalid argument"
    HELP=true
fi

if [ "$HELP" = true ] ; then
    echo "Usage: setup.sh [OPTIONS]"
    echo "Options:"
    echo "  -h, --help              Display this help message"
    echo "  --new-env               Create a new conda environment"
    echo "  --basic                 Install basic dependencies"
    echo "  --flash-attn            Install flash-attention"
    echo "  --cumesh                Install cumesh"
    echo "  --o-voxel               Install o-voxel"
    echo "  --flexgemm              Install flexgemm"
    echo "  --nvdiffrast            Install nvdiffrast"
    echo "  --nvdiffrec             Install nvdiffrec"
    return
fi

# Get system information
WORKDIR=$(pwd)
if command -v nvidia-smi > /dev/null; then
    PLATFORM="cuda"
elif command -v rocminfo > /dev/null; then
    PLATFORM="hip"
elif command -v xpu-smi > /dev/null || ls /dev/dri/renderD* > /dev/null 2>&1 || [ -e /dev/dxg ]; then
    PLATFORM="xpu"
else
    echo "Error: No supported GPU found"
    exit 1
fi

if [ "$NEW_ENV" = true ] ; then
    if [ "$PLATFORM" = "xpu" ] ; then
        conda create -n trellis2 python=3.12 -y
        conda activate trellis2
        pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/xpu
    else
        conda create -n trellis2 python=3.10
        conda activate trellis2
        if [ "$PLATFORM" = "cuda" ] ; then
            pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
        elif [ "$PLATFORM" = "hip" ] ; then
            pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/rocm6.2.4
        fi
    fi
fi

if [ "$BASIC" = true ] ; then
    if [ "$PLATFORM" = "xpu" ] ; then
        pip install --index-url https://download.pytorch.org/whl/xpu --extra-index-url https://pypi.org/simple \
            imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh transformers gradio==6.0.1 tensorboard pandas lpips zstandard kornia timm xatlas open3d-xpu==0.20.0
        pip install --no-deps git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
    else
        pip install imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh transformers gradio==6.0.1 tensorboard pandas lpips zstandard
        pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
        sudo apt install -y libjpeg-dev
        pip install pillow-simd
        pip install kornia timm
    fi
fi

if [ "$FLASHATTN" = true ] ; then
    if [ "$PLATFORM" = "cuda" ] ; then
        pip install flash-attn==2.7.3
    elif [ "$PLATFORM" = "hip" ] ; then
        echo "[FLASHATTN] Prebuilt binaries not found. Building from source..."
        mkdir -p /tmp/extensions
        git clone --recursive https://github.com/ROCm/flash-attention.git /tmp/extensions/flash-attention
        cd /tmp/extensions/flash-attention
        git checkout tags/v2.7.3-cktile
        GPU_ARCHS=gfx942 python setup.py install #MI300 series
        cd $WORKDIR
    else
        echo "[FLASHATTN] Unsupported platform: $PLATFORM"
    fi
fi

if [ "$NVDIFFRAST" = true ] ; then
    if [ "$PLATFORM" = "cuda" ] ; then
        mkdir -p /tmp/extensions
        git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast
        pip install /tmp/extensions/nvdiffrast --no-build-isolation
    else
        echo "[NVDIFFRAST] Unsupported platform: $PLATFORM"
    fi
fi

if [ "$NVDIFFREC" = true ] ; then
    if [ "$PLATFORM" = "cuda" ] ; then
        mkdir -p /tmp/extensions
        git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/extensions/nvdiffrec
        pip install /tmp/extensions/nvdiffrec --no-build-isolation
    else
        echo "[NVDIFFREC] Unsupported platform: $PLATFORM"
    fi
fi

if [ "$CUMESH" = true ] ; then
    if [ "$PLATFORM" = "xpu" ] ; then
        echo "[CUMESH] Not needed on XPU (uses Open3D)"
    else
        mkdir -p /tmp/extensions
        git clone https://github.com/JeffreyXiang/CuMesh.git /tmp/extensions/CuMesh --recursive
        pip install /tmp/extensions/CuMesh --no-build-isolation
    fi
fi

if [ "$FLEXGEMM" = true ] ; then
    if [ "$PLATFORM" = "xpu" ] ; then
        echo "[FLEXGEMM] Not needed on XPU (uses Open3D SYCL)"
    else
        mkdir -p /tmp/extensions
        git clone https://github.com/JeffreyXiang/FlexGEMM.git /tmp/extensions/FlexGEMM --recursive
        pip install /tmp/extensions/FlexGEMM --no-build-isolation
    fi
fi

if [ "$OVOXEL" = true ] ; then
    mkdir -p /tmp/extensions
    rm -rf /tmp/extensions/o-voxel
    cp -r o-voxel /tmp/extensions/o-voxel
    if [ "$PLATFORM" = "xpu" ] ; then
        FORCE_CUDA=0 BUILD_TARGET=xpu pip install /tmp/extensions/o-voxel --no-build-isolation \
            --index-url https://download.pytorch.org/whl/xpu --extra-index-url https://pypi.org/simple
    else
        pip install /tmp/extensions/o-voxel --no-build-isolation
    fi
fi
