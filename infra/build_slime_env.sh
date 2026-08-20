#!/bin/bash
# build_slime_env.sh — 在任意带 NVIDIA GPU 的 Linux 机器上重建 search-harness 的
# slime 训练环境（conda 前缀环境 + pip CUDA 轮子 + 系统 nvcc 的混合工具链）。
#
# 本脚本是 INFRA.zh-CN.md §3「环境构建」的可执行版（第 4 节踩坑手册逐条对应）；
# 各阶段以 marker 文件记录进度，中断后可安全重跑（set -e 会在失败阶段停住，
# 修好问题后再次执行本脚本即可从断点继续）。
#
# 用法：
#   bash infra/build_slime_env.sh                 # 默认配置（A800，$HOME/autodl-fs）
#   BASE_DIR=/data  ENV=/data/envs/slime CUDA_ARCHS=9.0 \
#     bash infra/build_slime_env.sh               # H100 等 sm_90 机器
#
# 可覆盖变量（均可用环境变量传入）：
#   BASE_DIR        工作根目录（slime/Megatron-LM/sglang/apex 源码 + conda 环境都放这里）
#   ENV             conda 环境前缀路径（默认 $BASE_DIR/conda-envs/slime）
#   CONDA_INIT      conda.sh 位置（默认 /root/miniconda3/etc/profile.d/conda.sh）
#   CUDA_ARCHS      GPU 架构：A100/A800=8.0，H100/H800=9.0（默认 8.0）
#   PIP_INDEX_URL   pip 主索引（默认官方 PyPI；有稳定镜像可覆盖）
#   NO_PROXY_BYPASS 置 1 时对 pytorch/sglang 域名直连（默认 0，代理慢的云机器开）
#
# 已知前提：系统装有 CUDA 12.1 开发工具（/usr/local/cuda 下有 nvcc、include、
# lib64），且 conda 已可用（miniconda/anaconda 均可）。缺系统 nvcc 的机器
# （如纯 driver 环境）请先装 cuda-toolkit-12-1，再跑本脚本。

set -euo pipefail

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

BASE_DIR=${BASE_DIR:-"$HOME/autodl-fs"}
ENV=${ENV:-"$BASE_DIR/conda-envs/slime"}
CONDA_INIT=${CONDA_INIT:-"/root/miniconda3/etc/profile.d/conda.sh"}
CUDA_ARCHS=${CUDA_ARCHS:-"8.0"}
PIP_INDEX_URL=${PIP_INDEX_URL:-"https://pypi.org/simple"}
export BASE_DIR ENV CUDA_ARCHS PIP_INDEX_URL

# 版本 pin（与 INFRA.zh-CN.md §2 版本矩阵保持一致，勿随意改动）
SLIME_COMMIT="2fa9a442f2f4d4e6ec4041fe110e0319af56ba4d"
SGLANG_COMMIT="0b3bb0cbe31873994c9f989fddfe2f87ca839fdd"
MEGATRON_COMMIT="1dcf0dafa884ad52ffb243625717a3471643e087"
TMS_COMMIT="8d30c59ca12a68d9deccbc9c6599076a1218cbc5"
PATCH_VERSION="v0.5.15.post1"
FA2_WHEEL="https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.11/flash_attn-2.8.3%2Bcu12torch2.11cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
FA2_SHA256="3d0c8e60f820321eedd7166e79c33cb816263d8be6e35c3f5ba8fe2df6fea697"
SGLANG_ROUTER_WHEEL="https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-9daabcd/sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl"

MARK_DIR="$ENV/.build-markers"
mkdir -p "$BASE_DIR" "$MARK_DIR"

mark() { mkdir -p "$MARK_DIR"; touch "$MARK_DIR/$1"; }
done_marker() { [[ -f "$MARK_DIR/$1" ]]; }
step() { echo; echo "===== [$1] ====="; }

source "$CONDA_INIT"

# 代理慢的云机器：对 pytorch.org / pypi.nvidia.com 等直连（见 INFRA 4.3#2）
if [[ "${NO_PROXY_BYPASS:-0}" == "1" ]]; then
  export no_proxy="localhost,127.0.0.1,.pytorch.org,.pypi.org,.nvidia.com,.sglang.ai"
  export NO_PROXY="$no_proxy"
fi

SITE="$ENV/lib/python3.12/site-packages"
CUDA_HOME="$ENV/cuda_home"
export CUDA_HOME
export NVTE_CUDA_ARCHS="$CUDA_ARCHS"
export TORCH_CUDA_ARCH_LIST="$CUDA_ARCHS"
export TMPDIR="$BASE_DIR/tmp"
mkdir -p "$TMPDIR"

# 所有编译阶段都要能找到 cicc（INFRA 4.1#3）与系统 nvcc
export PATH="/usr/local/cuda/bin:/usr/local/cuda/nvvm/bin:$PATH"

# ---------------------------------------------------------------------------
# 阶段 1：conda 环境
# ---------------------------------------------------------------------------
step "1/14 conda 环境"
if [[ ! -x "$ENV/bin/python" ]]; then
  conda create -p "$ENV" python=3.12 pip -c conda-forge -y
  # sglang 的 editable 安装要编译 Rust 扩展（sglang-grpc）
  conda install -p "$ENV" -c conda-forge rust -y
fi
conda activate "$ENV"

# 系统盘省空间：pip 缓存与临时目录全部放工作根目录（INFRA 4.5#2）
mkdir -p "$ENV/pip.conf.d"
cat > "$ENV/pip.conf" <<EOF
[global]
cache-dir = $BASE_DIR/pip-cache
EOF
export PIP_CONFIG_FILE="$ENV/pip.conf"

# ---------------------------------------------------------------------------
# 阶段 2：CUDA 工具链（pip 轮子 12.9 + 系统 nvcc 12.1 混合，INFRA 3.2/4.1）
# ---------------------------------------------------------------------------
step "2/14 CUDA 工具链组装"
if ! done_marker cuda_home; then
  pip install \
    nvidia-cuda-nvcc-cu12==12.9.86 nvidia-cuda-runtime-cu12 \
    nvidia-cuda-nvrtc-cu12 nvidia-cuda-cupti-cu12 nvidia-cudnn-cu12==9.16.0.29 \
    nvidia-nccl-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
    nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-nvjitlink-cu12 cuda-python==12.9

  mkdir -p "$CUDA_HOME/include" "$CUDA_HOME/lib" "$CUDA_HOME/bin"
  # 合并 nvidia 轮子的头文件/库（pip 轮子布局：nvidia/<pkg>/{include,lib}）
  for d in "$SITE"/nvidia/*/include; do ln -sf "$d"/* "$CUDA_HOME/include/"; done
  for d in "$SITE"/nvidia/*/lib;     do ln -sf "$d"/* "$CUDA_HOME/lib/";     done

  # 系统 12.1 的头文件补丁（INFRA 4.1#6-7）：thrust/cub/cuda-std/nv 用 12.1 版本
  # （flashinfer 自带 CCCL 是 CUDA 13 时代的，12.1 nvcc 编译不过）
  cp -rn /usr/local/cuda/include/nv     "$CUDA_HOME/include/"
  cp -rn /usr/local/cuda/include/thrust "$CUDA_HOME/include/"
  cp -rn /usr/local/cuda/include/cub    "$CUDA_HOME/include/"
  mkdir -p "$CUDA_HOME/include/cuda"
  cp -rn /usr/local/cuda/include/cuda/std "$CUDA_HOME/include/cuda/"

  # driver_types.h 必须用 12.9 版（INFRA 4.1#8：cudaGraphDeviceNode_t 等新类型）
  ln -sf "$SITE/nvidia/cuda_runtime/include/driver_types.h" "$CUDA_HOME/include/driver_types.h"

  # 链接期兼容（INFRA 4.1#4-5）：剔除 12.9 device runtime 静态库（12.1 nvlink
  # 拒收 "newer than toolkit"）；其余库建无版本号软链（-lcudart 等）
  rm -f "$CUDA_HOME/lib"/libcudadevrt.a "$CUDA_HOME/lib"/libcudart_static.a
  for f in "$CUDA_HOME"/lib/lib*.so.*; do
    base=$(basename "$f"); name=${base%%.so.*}
    [[ -e "$CUDA_HOME/lib/$name.so" ]] || ln -sf "$base" "$CUDA_HOME/lib/$name.so"
  done

  ln -sf /usr/local/cuda/bin/nvcc "$CUDA_HOME/bin/nvcc"
  ln -sfn "$CUDA_HOME/lib" "$CUDA_HOME/lib64"

  # 冒烟编译验证：sm_80/90 测试内核必须能编译+链接（INFRA 3.2 的验证手段）
  cat > /tmp/smoke_cuda.cu <<'EOF'
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
__global__ void k(float *x) { x[threadIdx.x] = 1.0f; }
int main() { float *d; cudaMalloc(&d, 4); k<<<1, 1>>>(d); return 0; }
EOF
  "$CUDA_HOME/bin/nvcc" -arch=sm_${CUDA_ARCHS/./} /tmp/smoke_cuda.cu \
    -I"$CUDA_HOME/include" -L"$CUDA_HOME/lib" -lcudart -o /tmp/smoke_cuda
  mark cuda_home
fi

# 激活钩子（幂等重写；INFRA 3.4）：运行期 libcudnn/libcublas 与 CXXABI 都要它
mkdir -p "$ENV/etc/conda/activate.d"
cat > "$ENV/etc/conda/activate.d/env_vars.sh" <<EOF
export LD_LIBRARY_PATH="\$CONDA_PREFIX/cuda_home/lib:\$CONDA_PREFIX/lib:\$LD_LIBRARY_PATH"
EOF

# ---------------------------------------------------------------------------
# 阶段 3：sglang（先装，后换血 torch/nvidia；INFRA 3.3#1）
# ---------------------------------------------------------------------------
step "3/14 sglang"
if ! done_marker sglang; then
  if [[ ! -d "$BASE_DIR/sglang" ]]; then
    git clone https://github.com/sgl-project/sglang.git "$BASE_DIR/sglang"
  fi
  ( cd "$BASE_DIR/sglang" && git checkout "$SGLANG_COMMIT" )
  pip install -e "$BASE_DIR/sglang/python[all]" \
    --extra-index-url "https://download.pytorch.org/whl/cu129"
  mark sglang
fi

# ---------------------------------------------------------------------------
# 阶段 4：torch cu129 三件套（INFRA 3.3#2）
# ---------------------------------------------------------------------------
step "4/14 torch pin"
if ! done_marker torch; then
  pip install --force-reinstall --no-deps \
    "torch==2.11.0+cu129" "torchvision==0.26.0+cu129" "torchaudio==2.11.0+cu129" \
    --index-url "https://download.pytorch.org/whl/cu129"
  mark torch
fi

# ---------------------------------------------------------------------------
# 阶段 5：nvidia 库换血 cu13 → cu12（INFRA 3.3#3；sglang 依赖会拖入 cu13）
# ---------------------------------------------------------------------------
step "5/14 nvidia cu12 换血"
if ! done_marker nvidia_cu12; then
  pip uninstall -y \
    nvidia-cublas nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime \
    nvidia-cudnn-cu13 nvidia-cufft nvidia-cufile nvidia-curand nvidia-cusolver \
    nvidia-cusparse nvidia-cusparselt-cu13 nvidia-nccl-cu13 nvidia-nvjitlink \
    nvidia-nvshmem-cu13 nvidia-nvtx nvidia-cutlass-dsl-libs-cu13 \
    || true
  pip install --force-reinstall --no-deps \
    nvidia-cublas-cu12 nvidia-cuda-cupti-cu12 nvidia-cuda-nvrtc-cu12 \
    nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12==9.16.0.29 nvidia-cufft-cu12 \
    nvidia-cufile-cu12 nvidia-curand-cu12 nvidia-cusolver-cu12 \
    nvidia-cusparse-cu12 nvidia-cusparselt-cu12 nvidia-nccl-cu12 \
    nvidia-nvjitlink-cu12 nvidia-nvshmem-cu12 nvidia-nvtx-cu12 \
    --extra-index-url "https://download.pytorch.org/whl/cu129" \
    --index-url "$PIP_INDEX_URL"
  mark nvidia_cu12
fi

# ---------------------------------------------------------------------------
# 阶段 6：flash-attn 2.8.3 社区轮子（INFRA 3.3#4；官方无此组合）
# ---------------------------------------------------------------------------
step "6/14 flash-attn"
if ! done_marker fa2; then
  pip uninstall -y flash-attn-4 flash_attn_4 || true
  pip install --no-deps "$FA2_WHEEL#sha256=$FA2_SHA256"
  pip install flash-linear-attention==0.4.2
  mark fa2
fi

# ---------------------------------------------------------------------------
# 阶段 7：transformer_engine 2.16.1（INFRA 3.3#6，三包；torch 包 sdist 编译）
# ---------------------------------------------------------------------------
step "7/14 transformer_engine"
if ! done_marker te; then
  # cu12 轮子在 pypi.nvidia.com（代理慢的机器比 PyPI 直连快）；torch 包 sdist 编译约 15min
  pip install --no-build-isolation "transformer_engine[pytorch]==2.16.1" \
    --extra-index-url "https://pypi.nvidia.com"
  mark te
fi

# ---------------------------------------------------------------------------
# 阶段 8：apex 源码编译（INFRA 3.3#7 / 4.2#1：先注释 CUDA 版本硬检查）
# ---------------------------------------------------------------------------
step "8/14 apex"
if ! done_marker apex; then
  if [[ ! -d "$BASE_DIR/apex-src" ]]; then
    git clone https://github.com/NVIDIA/apex.git "$BASE_DIR/apex-src"
  fi
  ( cd "$BASE_DIR/apex-src" && git checkout 10417aceddd7d5d05d7cbf7b0fc2daad1105f8b4 )
  # 12.1 nvcc + 12.9 torch 会触发硬检查；minor 版本兼容实测通过（INFRA 4.2#1）
  sed -i 's/check_cuda_torch_binary_vs_bare_metal/# check_cuda_torch_binary_vs_bare_metal/' \
    "$BASE_DIR/apex-src/setup.py"
  pip install -v --no-build-isolation --no-cache-dir \
    --config-settings "--build-option=--cpp_ext --cuda_ext --parallel 8" \
    "$BASE_DIR/apex-src"
  mark apex
fi

# ---------------------------------------------------------------------------
# 阶段 9：torch_memory_saver（INFRA 3.3#8 / 4.6）
# ---------------------------------------------------------------------------
step "9/14 torch_memory_saver"
if ! done_marker tms; then
  # TMS_CUDA_MAJOR 必须作为命令前缀直传（pip 子进程会丢环境变量，4.2#4）
  TMS_CUDA_MAJOR=12 pip install -v --force-reinstall --no-build-isolation \
    --no-cache-dir "git+https://github.com/zhuzilin/torch_memory_saver.git@${TMS_COMMIT}"
  # pypi 版是 cu13 构建：删除 cu13 残留并让无版本名指向 cu12（4.6#2）。
  # .so 落在 site-packages 根目录：torch_memory_saver_hook_mode_{torch,preload}_cu12.abi3.so
  rm -f "$SITE"/torch_memory_saver_hook_mode_*_cu13.abi3.so
  for f in "$SITE"/torch_memory_saver_hook_mode_*_cu12.abi3.so; do
    ln -sfn "$(basename "$f")" "${f%%_cu12.abi3.so}.abi3.so"
  done
  mark tms
fi

# ---------------------------------------------------------------------------
# 阶段 10：modelopt 0.37（INFRA 3.3#9；0.45 死 extra，勿升）
# ---------------------------------------------------------------------------
step "10/14 modelopt"
if ! done_marker modelopt; then
  pip install "nvidia-modelopt[torch]==0.37.0" --no-build-isolation
  mark modelopt
fi

# ---------------------------------------------------------------------------
# 阶段 11：sglang-router fork（INFRA 3.3#10）
# ---------------------------------------------------------------------------
step "11/14 sglang-router"
if ! done_marker sglang_router; then
  pip install --force-reinstall "$SGLANG_ROUTER_WHEEL"
  python -c "import sglang_router; assert 'slime' in sglang_router.__version__"
  mark sglang_router
fi

# ---------------------------------------------------------------------------
# 阶段 12：Megatron-LM（INFRA 3.3#11；C++ 扩展需要 pybind11 + setuptools<80）
# ---------------------------------------------------------------------------
step "12/14 Megatron-LM"
if ! done_marker megatron; then
  pip install "setuptools<80.0.0" pybind11 "packaging>=24.2"
  if [[ ! -d "$BASE_DIR/Megatron-LM" ]]; then
    git clone https://github.com/NVIDIA/Megatron-LM.git --recursive "$BASE_DIR/Megatron-LM"
  fi
  ( cd "$BASE_DIR/Megatron-LM" && git checkout "$MEGATRON_COMMIT" )
  pip install -e "$BASE_DIR/Megatron-LM" --no-build-isolation
  mark megatron
fi

# ---------------------------------------------------------------------------
# 阶段 13：slime + 官方 patch（INFRA 3.3#12-13 / 4.8）
# ---------------------------------------------------------------------------
step "13/14 slime + patches"
if ! done_marker slime; then
  if [[ ! -d "$BASE_DIR/slime" ]]; then
    git clone https://github.com/THUDM/slime.git "$BASE_DIR/slime"
  fi
  SLIME_DIR="$BASE_DIR/slime"
  ( cd "$SLIME_DIR" && git checkout "$SLIME_COMMIT" )
  # 先装 slime 的纯 python 运行时依赖，再 --no-deps 装本体（防止 pip 重新
  # 解析依赖覆盖掉上面的 pin）
  pip install -r "$SLIME_DIR/requirements.txt"
  pip install -e "$SLIME_DIR" --no-deps
  pip install --no-build-isolation \
    "$SLIME_DIR/slime/backends/megatron_utils/kernels/int4_qat"

  patch_dir="$SLIME_DIR/docker/patch/${PATCH_VERSION}"
  [[ -d "$patch_dir" ]] || { echo "缺 patch 目录: $patch_dir" >&2; exit 1; }
  ( cd "$BASE_DIR/sglang"
    for p in sglang.patch sglang-top_p.patch sglang-release_hicache.patch sglang-pull_weights.patch; do
      [[ -f "$patch_dir/$p" ]] || continue
      if git apply --check "$patch_dir/$p" 2>/dev/null; then
        git apply "$patch_dir/$p"
      elif git apply --reverse --check "$patch_dir/$p" 2>/dev/null; then
        echo "$p 已打过，跳过"
      else
        echo "$p 无法干净应用" >&2; exit 1
      fi
    done )
  ( cd "$BASE_DIR/Megatron-LM"
    if git apply --reverse --check "$patch_dir/megatron.patch" 2>/dev/null; then
      echo "megatron.patch 已打过，跳过"
    else
      git update-index --refresh || true
      git apply "$patch_dir/megatron.patch" --3way
      ! git grep -n '^<<<<<<< ' -- . || { echo "megatron.patch 冲突" >&2; exit 1; }
    fi )
  mark slime
fi

# ---------------------------------------------------------------------------
# 阶段 14：尾 pin + 终检（INFRA 3.3#14 / 3.5）
# ---------------------------------------------------------------------------
step "14/14 尾 pin + 终检"
pip install nvidia-cudnn-cu12==9.16.0.29
pip install "numpy==1.26.4" "scipy==1.17.1" "kernels<0.15.0"

python - <<'PY'
import numpy, scipy, torch, torchaudio, torchvision
import sglang, sglang_router, slime
import transformer_engine, transformer_engine_torch
import megatron.core, apex, torch_memory_saver
from transformer_engine.pytorch import fp8
import modelopt.torch.opt

assert torch.__version__ == "2.11.0+cu129"
assert torch.version.cuda == "12.9"
assert torchaudio.__version__ == "2.11.0+cu129"
assert torchvision.__version__ == "0.26.0+cu129"
assert "slime" in sglang_router.__version__
assert numpy.__version__ == "1.26.4"
assert scipy.__version__ == "1.17.1"
print("slime 环境终检通过")
PY

echo
echo "完成。后续："
echo "  1) 数据/模型：bash infra/bootstrap_data.sh"
echo "  2) 训练冒烟：python experiments/train.py --smoke --num-gpus 1 --experiment searchgym"
