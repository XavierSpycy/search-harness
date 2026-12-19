#!/bin/bash
# build_slime_env.sh — 在任意带 NVIDIA GPU 的 Linux 机器上重建 search-harness 的
# slime 训练环境（conda 前缀环境 + pip CUDA 轮子 + 系统 nvcc 的混合工具链）。
#
# 本脚本是 docs/infra.zh-CN.md §3「环境构建」的可执行版（第 4 节踩坑手册逐条对应）；
# 各阶段以 marker 文件记录进度，中断后可安全重跑（set -e 会在失败阶段停住，
# 修好问题后再次执行本脚本即可从断点继续）。
#
# 用法：
#   BASE_DIR=/path/to/base bash infra/build_slime_env.sh   # A800 等 sm_80 机器
#   BASE_DIR=/data  ENV=/data/envs/slime CUDA_ARCHS=9.0 \
#     bash infra/build_slime_env.sh               # H100 等 sm_90 机器
#
# 可覆盖变量（均可用环境变量传入）：
#   BASE_DIR        工作根目录（slime/Megatron-LM/sglang/apex 源码 + conda 环境都放这里）
#   ENV             conda 环境前缀路径（默认 $BASE_DIR/conda-envs/slime）
#   CONDA_INIT      conda.sh 位置（必填）
#   CUDA_ARCHS      GPU 架构：A100/A800=8.0，H100/H800=9.0（默认 8.0）
#   PIP_INDEX_URL   pip 主索引（默认官方 PyPI；有稳定镜像可覆盖）
#   NO_PROXY_BYPASS 置 1 时对 pytorch/sglang 域名直连（默认 0，代理慢的云机器开）
#
# 已知前提：conda 已可用（miniconda/anaconda 均可）。编译器二选一：机器有完整
# 系统 CUDA 12.x（/usr/local/cuda 有 nvcc、nvvm/bin/cicc、include/{thrust,cub,
# nv,cuda/std}）就用系统工具链；否则（纯 driver / 不完整工具链）脚本自动下载
# conda-forge 的 12.1 编译器族 4 个钉死构建包解包使用，无需手工装 cuda-toolkit。

set -euo pipefail

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

: "${BASE_DIR:?必须设置 BASE_DIR（工作根目录，slime/Megatron-LM/conda 环境都放这里）}"
: "${CONDA_INIT:?必须设置 CONDA_INIT（conda.sh 的路径）}"
ENV=${ENV:-"$BASE_DIR/conda-envs/slime"}
CUDA_ARCHS=${CUDA_ARCHS:-"8.0"}
PIP_INDEX_URL=${PIP_INDEX_URL:-"https://pypi.org/simple"}
export BASE_DIR ENV CUDA_ARCHS PIP_INDEX_URL

# 版本 pin（与 docs/infra.zh-CN.md §2 版本矩阵保持一致，勿随意改动）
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

# 编译期 PATH 兜底入口在阶段 2 末尾统一设（$CUDA_HOME/bin）。nvcc 按自身路径
# 反推 profile/cicc/crt（不走 PATH，不同版本行为不一，INFRA 4.1#3），
# 预置 /usr/local/cuda 的 PATH 依赖已移除。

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
# 阶段 2：CUDA 工具链（pip 轮子 12.9 + nvcc 12.1 编译器，INFRA 3.2/4.1）
# 编译器 donor 二选一（两条路径都组装成自包含的 $CUDA_HOME，不依赖 PATH 注入）：
#   system — 机器有完整系统 CUDA 12.x（/usr/local/cuda 的 nvcc + nvvm/bin/cicc
#            + include/{thrust,cub,nv,cuda/std}；非 12.x 或不完整的系统工具链
#            也走 conda，保持组装结果确定）
#   conda  — 纯 driver / 不完整工具链：下载钉死构建的 conda-forge 12.1 编译器族
#            4 个 .conda 包（sha256 校验）手工解包成 donor（nvcc/cicc/12.1 头/
#            静态库），不经过 conda solver
# nvcc 按自身路径反推 nvcc.profile/cicc/crt（不走 PATH，INFRA 4.1#3），所以
# 编译器全家桶必须真实拷贝进 $CUDA_HOME/bin、nvvm 建兄弟目录软链——旧版的
# 「软链 nvcc + donor 目录塞 PATH」在缺 cicc 的机器上会直接 "cicc: not found"。
# ---------------------------------------------------------------------------
step "2/14 CUDA 工具链组装"
# 重跑护栏：marker 丢失、缺 nvcc/profile、或 nvcc 还是旧版软链布局（软链会
# 让 cp 穿透写目标、且不自包含）都会触发重建
if ! done_marker cuda_home || [[ ! -x "$CUDA_HOME/bin/nvcc" || ! -f "$CUDA_HOME/bin/nvcc.profile" || -L "$CUDA_HOME/bin/nvcc" ]]; then
  # 头/库合并只在阶段 2 跑一次：所有带 include/lib 的 cu12 轮子都要在这里
  # 就位（nvtx/cufile/cusparselt/nvshmem 原来只在阶段 5 装，导致合并缺席
  # nvtx3/nvToolsExt.h 等头文件——阶段 5 的 --force-reinstall 幂等无冲突）
  pip install \
    nvidia-cuda-nvcc-cu12==12.9.86 nvidia-cuda-runtime-cu12 \
    nvidia-cuda-nvrtc-cu12 nvidia-cuda-cupti-cu12 nvidia-cudnn-cu12==9.17.1.4 \
    nvidia-nccl-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
    nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-nvjitlink-cu12 \
    nvidia-cufile-cu12 nvidia-cusparselt-cu12 nvidia-nvshmem-cu12 nvidia-nvtx-cu12 \
    cuda-python==12.9

  # donor 探测：完整系统 CUDA 12.x 优先；否则 conda-forge 装 12.1 编译器族。
  # 「完整」= nvcc + nvvm/bin/cicc + 四个 12.1 头目录齐全（缺任一项——包括
  # 被改动过的非标准布局——都走 conda，保证组装结果确定）
  if [[ -x /usr/local/cuda/bin/nvcc ]] && /usr/local/cuda/bin/nvcc --version | grep -q "release 12\." \
     && [[ -x /usr/local/cuda/nvvm/bin/cicc && -d /usr/local/cuda/include/thrust \
        && -d /usr/local/cuda/include/cub && -d /usr/local/cuda/include/nv \
        && -d /usr/local/cuda/include/cuda/std ]]; then
    TK_BIN=/usr/local/cuda/bin
    TK_NVVM=/usr/local/cuda/nvvm
    TK_INC=/usr/local/cuda/include
    TK_LIB=/usr/local/cuda/targets/x86_64-linux/lib
    [[ -f "$TK_LIB/libcudadevrt.a" ]] || TK_LIB=/usr/local/cuda/lib64
  else
    # conda 分支：不跑 conda solver（conda-forge repodata 求解在内存受限机器上
    # 实测被 OOM kill），改为下载钉死构建的 .conda 包（sha256 校验）手工解包
    # 成 donor。清单 = 12.1.105 编译器族最小闭包（编译器/nvvm/12.1 头/静态库，
    # 4 个包，已在纯 driver 模拟机上验证可编译链接）；不含 conda 的 gcc 工具链
    # ——host 编译仍用系统 gcc（与旧前提一致）
    CUDA_PKGS_DIR="$BASE_DIR/cuda-pkgs"
    CUDA_DONOR="$ENV/.cuda121-donor"
    mkdir -p "$CUDA_PKGS_DIR"
    # name|version|build|subdir|sha256（conda-forge 直链；文件名在镜像站不变。
    # 注意 cuda-cudart-static_linux-64 虽名带 _linux-64，发布在 noarch 子目录）
    while IFS='|' read -r _pkg _ver _build _subdir _sha; do
      [[ -n "$_pkg" && "$_pkg" != \#* ]] || continue
      f="$CUDA_PKGS_DIR/$_pkg-$_ver-$_build.conda"
      if [[ ! -f "$f" ]]; then
        curl -fL -o "$f.tmp" \
          "https://conda.anaconda.org/conda-forge/$_subdir/$_pkg-$_ver-$_build.conda" \
          && mv "$f.tmp" "$f"
      fi
      echo "$_sha  $f" | sha256sum -c - >/dev/null || { echo "sha256 校验失败: $f" >&2; exit 1; }
    done <<'EOF'
cuda-nvcc-tools|12.1.105|hd3aeb46_0|linux-64|7c26403ff51f787e91bff8e3bd5f40abc7d2e4e4297a1e5590ab4d0067435e41
cuda-nvcc-impl|12.1.105|hd3aeb46_0|linux-64|b5e3c5c4a0345d22fa99e3e933f2a0d059fc62fad6c59cabdb6b18a308177cde
cuda-cudart-static_linux-64|12.1.105|h59595ed_0|noarch|0b3744f02967b1c8863eaac64ce79c403cdf71b3a34231385032d45102b1ef92
cuda-cccl-impl|2.0.1|ha770c72_1|linux-64|ed4849450d9e00f99b735716e70d7b100d80ea8021b8b415674c6369c8619ce1
EOF
    # 解包成 donor（幂等重建；cph 在部分环境不可用，用 unzip+zstd+tar 手工解）
    ZSTD_BIN="$(dirname "$(dirname "$CONDA_EXE")")/bin/zstd"   # conda base 自带 zstd
    rm -rf "$CUDA_DONOR" && mkdir -p "$CUDA_DONOR"
    for f in "$CUDA_PKGS_DIR"/cuda-*.conda; do
      ( cd "$CUDA_DONOR" \
        && unzip -o -q "$f" \
        && for z in pkg-*.tar.zst; do "$ZSTD_BIN" -q -d "$z" && tar -xf "${z%.zst}" && rm -f "${z%.zst}"; done \
        && rm -f pkg-*.tar.zst )
    done
    # 归一化：cccl-impl 的头（nv/thrust/cub/cuda-std）在 include/ 根层，
    # 移到 targets/x86_64-linux/include 与 cudart-static_linux-64 的 lib 汇合
    if [[ -d "$CUDA_DONOR/include/thrust" ]]; then
      mkdir -p "$CUDA_DONOR/targets/x86_64-linux/include"
      for h in nv thrust cub cuda; do
        [[ -e "$CUDA_DONOR/targets/x86_64-linux/include/$h" ]] || \
          mv "$CUDA_DONOR/include/$h" "$CUDA_DONOR/targets/x86_64-linux/include/$h"
      done
    fi
    TK_BIN="$CUDA_DONOR/bin"
    TK_NVVM="$CUDA_DONOR/nvvm"
    TK_INC="$CUDA_DONOR/targets/x86_64-linux/include"
    TK_LIB="$CUDA_DONOR/targets/x86_64-linux/lib"
    DONOR_LINK_HEADERS=1
  fi

  mkdir -p "$CUDA_HOME/include" "$CUDA_HOME/lib" "$CUDA_HOME/bin" "$CUDA_HOME/lib/stubs"
  # 12.1 CCCL 四路径先清后建（自愈式）：旧残留可能是真实目录（cp 时代）/
  # 软链/文件。ln -sfn 对「真实目录」目标不生效（-n 只防软链穿透，对真实
  # 目录会静默建进目录内部——实测退出码 0 但布局错），必须在合并轮子头
  # 之前清掉：重跑（marker 丢失重建）时合并步骤会撞上上次 cp 落位的真实目录
  rm -rf "$CUDA_HOME/include/nv" "$CUDA_HOME/include/thrust" \
         "$CUDA_HOME/include/cub" "$CUDA_HOME/include/cuda"
  # 合并 nvidia 轮子的头文件/库（pip 轮子布局：nvidia/<pkg>/{include,lib}）。
  # 排除 nvidia/cu13：sglang 拖入的 CUDA 13 编译器残留，其 crt/ 等头文件
  # （13.3 版）会盖掉 12.9 轮子同款头（glob 字母序 cu13 在后，后者覆盖前者）
  for d in "$SITE"/nvidia/*/include; do
    [[ "$d" == */nvidia/cu13/include ]] && continue
    ln -sfn "$d"/* "$CUDA_HOME/include/"
  done
  for d in "$SITE"/nvidia/*/lib; do
    [[ "$d" == */nvidia/cu13/lib ]] && continue
    ln -sfn "$d"/* "$CUDA_HOME/lib/"
  done

  # 12.1 头文件补丁（INFRA 4.1#6-7）：thrust/cub/cuda/nv 用 donor 的 12.1
  # 版本（flashinfer 自带 CCCL 是 CUDA 13 时代的，12.1 nvcc 编译不过；
  # 合并可能已引入轮子版同名目录，落位前必须再清一次）。
  # cuda/ 必须整目录落位：不止 std/，还有 annotated_ptr/atomic/barrier/
  # functional/latch/pipeline/semaphore 等 libcu++ 扩展头（TE 的 fused
  # attention 会 #include <cuda/pipeline>，只复制 std 会在编译期缺头）。
  # （旧布局曾把 cuda/ 软链到系统 include，mkdir -p 会静默穿透软链把
  # std 写到系统目录里去——rm -rf 只删链本身，自愈）
  rm -rf "$CUDA_HOME/include/nv" "$CUDA_HOME/include/thrust" \
         "$CUDA_HOME/include/cub" "$CUDA_HOME/include/cuda"
  if [[ "${DONOR_LINK_HEADERS:-0}" == "1" ]]; then
    # conda donor 常驻 $ENV/.cuda121-donor：软链省 inode（配额受限机器友好）
    ln -sfn "$TK_INC/nv"     "$CUDA_HOME/include/nv"
    ln -sfn "$TK_INC/thrust" "$CUDA_HOME/include/thrust"
    ln -sfn "$TK_INC/cub"    "$CUDA_HOME/include/cub"
    ln -sfn "$TK_INC/cuda"   "$CUDA_HOME/include/cuda"
  else
    cp -r "$TK_INC/nv"     "$CUDA_HOME/include/"
    cp -r "$TK_INC/thrust" "$CUDA_HOME/include/"
    cp -r "$TK_INC/cub"    "$CUDA_HOME/include/"
    cp -r "$TK_INC/cuda"   "$CUDA_HOME/include/"
  fi

  # driver_types.h 必须用 12.9 版（INFRA 4.1#8：cudaGraphDeviceNode_t 等新类型）
  ln -sfn "$SITE/nvidia/cuda_runtime/include/driver_types.h" "$CUDA_HOME/include/driver_types.h"

  # 链接期兼容（INFRA 4.1#4-5）：剔除 12.9 device runtime 静态库（12.1 nvlink
  # 拒收 "newer than toolkit"），换 donor 的 12.1 版放 lib/stubs（profile 会 -L
  # 到它）；其余库建无版本号软链（-lcudart 等）
  rm -f "$CUDA_HOME/lib"/libcudadevrt.a "$CUDA_HOME/lib"/libcudart_static.a
  rm -rf "$CUDA_HOME/lib/stubs" && mkdir -p "$CUDA_HOME/lib/stubs"
  for a in libcudadevrt.a libcudart_static.a libculibos.a; do
    cp "$TK_LIB/$a" "$CUDA_HOME/lib/stubs/"
  done
  for f in "$CUDA_HOME"/lib/lib*.so.*; do
    base=$(basename "$f"); name=${base%%.so.*}
    [[ -e "$CUDA_HOME/lib/$name.so" ]] || ln -sfn "$base" "$CUDA_HOME/lib/$name.so"
  done

  # 编译器全家桶真实拷贝 + 自写 profile：nvcc 的 _HERE_ 来自自身路径，
  # profile/cicc/crt 必须落位在 $CUDA_HOME（自包含，任何机器同构）。
  # 先 rm 旧残留——旧布局的软链会让 cp 穿透写入软链目标（曾把系统 nvcc
  # 覆盖成 donor 版本），rm 只删链/文件本身
  for t in nvcc ptxas cudafe++ fatbinary nvlink bin2c; do
    rm -f "$CUDA_HOME/bin/$t"
    cp "$TK_BIN/$t" "$CUDA_HOME/bin/"
  done
  rm -rf "$CUDA_HOME/bin/crt"
  cp -r "$TK_BIN/crt" "$CUDA_HOME/bin/crt"
  ln -sfn "$TK_NVVM" "$CUDA_HOME/nvvm"
  cat > "$CUDA_HOME/bin/nvcc.profile" <<'EOF'
TOP              = $(_HERE_)/..

NVVMIR_LIBRARY_DIR = $(TOP)/$(_NVVM_BRANCH_)/libdevice

LD_LIBRARY_PATH += $(TOP)/lib:
PATH            += $(TOP)/$(_NVVM_BRANCH_)/bin:$(_HERE_):

INCLUDES        +=  "-I$(TOP)/include" $(_SPACE_)

LIBRARIES        =+ $(_SPACE_) "-L$(TOP)/lib/stubs" "-L$(TOP)/lib"

CUDAFE_FLAGS    +=
PTXAS_FLAGS     +=
EOF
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
export PATH="$CUDA_HOME/bin:$PATH"  # 编译期兜底入口（conda activate 之外也可见）

# 激活钩子（幂等重写；INFRA 3.4）：运行期 libcudnn/libcublas 与 CXXABI 都要它
mkdir -p "$ENV/etc/conda/activate.d"
cat > "$ENV/etc/conda/activate.d/env_vars.sh" <<EOF
export LD_LIBRARY_PATH="\$CONDA_PREFIX/cuda_home/lib:\$CONDA_PREFIX/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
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
    nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12==9.17.1.4 nvidia-cufft-cu12 \
    nvidia-cufile-cu12 nvidia-curand-cu12 nvidia-cusolver-cu12 \
    nvidia-cusparse-cu12 nvidia-cusparselt-cu12 nvidia-nccl-cu12 \
    nvidia-nvjitlink-cu12 nvidia-nvshmem-cu12 nvidia-nvtx-cu12 \
    --extra-index-url "https://download.pytorch.org/whl/cu129" \
    --index-url "$PIP_INDEX_URL"
  # sglang 基础依赖 cuda-python>=13.0 会把阶段 2 的 12.9 升到 13.x：
  # cuda-python 13 的 driver API 绑定在 CUDA 12.x 驱动上不可用（lock 的
  # 冒烟验证状态 = 12.9.0），必须降回来。flashinfer_python[cu13] 的
  # extra 元数据同时改标 cu12（本体无二进制差异，cubin/JIT 不变；
  # libs-cu13 已在上方卸载，重装只更新依赖声明使 pip check 干净）
  pip install --force-reinstall --no-deps cuda-python==12.9
  pip install --force-reinstall --no-deps "flashinfer-python[cu12]==0.6.12"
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
  # 12.1 nvcc + 12.9 torch 会触发硬检查；minor 版本兼容实测通过（INFRA 4.2#1）。
  # 只锚定「调用行」注释（^缩进 + 函数名 + 左括号）：无锚全局替换会把 def 行
  # 也改成 `def # check...` → SyntaxError；已注释行不匹配，幂等可重跑
  sed -i -E 's/^([[:space:]]*)(check_cuda_torch_binary_vs_bare_metal\()/\1# \2/' \
    "$BASE_DIR/apex-src/setup.py"
  python -m py_compile "$BASE_DIR/apex-src/setup.py"   # 语法护栏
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
pip install nvidia-cudnn-cu12==9.17.1.4
pip install "numpy==1.26.4" "scipy==1.17.1" "kernels<0.15.0"

# 终检按内存峰值拆组（各组件同进程实测：torch 组 ~600MB、sglang 组 ~740MB、
# TE/megatron/apex 组 ~790MB、modelopt 与 torch 同进程 >2GB）——
# 内存受限（cgroup 2GB 级）机器上单进程全导入会被 OOM kill
python - <<'PY'
import numpy, scipy, torch, torchaudio, torchvision
assert torch.__version__ == "2.11.0+cu129"
assert torch.version.cuda == "12.9"
assert torchaudio.__version__ == "2.11.0+cu129"
assert torchvision.__version__ == "0.26.0+cu129"
assert numpy.__version__ == "1.26.4"
assert scipy.__version__ == "1.17.1"
print("终检 1/4：torch/numpy/scipy OK")
PY
python - <<'PY'
import sglang, sglang_router, slime
assert "slime" in sglang_router.__version__
print("终检 2/4：sglang/slime OK")
PY
python - <<'PY'
import transformer_engine, transformer_engine_torch
import megatron.core, apex, torch_memory_saver
from transformer_engine.pytorch import fp8
print("终检 3/4：TE/megatron/apex/TMS OK")
PY
# modelopt 与 torch 同进程实测 >2GB：单独进程跑。退出码 137（=SIGKILL，
# 内存受限机器被 OOM kill）属机器限制，提示后不中断；其余非零退出码是
# 真实导入错误（缺依赖/版本冲突），必须立即失败而不是被吞掉。
# 注意取码必须写成 `|| code=$?`：裸 `cmd; code=$?` 在 set -e 下，cmd 失败
# 会在赋值前就终止脚本（|| 链左侧失败豁免 set -e）
code=0
python - <<'PY' || code=$?
import modelopt.torch.opt
print("终检 4/4：modelopt OK")
PY
if (( code == 137 )); then
  echo "警告：modelopt 导入被内存上限 kill（内存受限机器，非环境问题）"
elif (( code != 0 )); then
  echo "modelopt 导入失败（退出码 $code）——非 OOM，属真实环境问题，请核查" >&2
  exit 1
fi

echo
echo "完成。后续："
echo "  1) 数据/模型：bash infra/bootstrap_data.sh"
echo "  2) 训练冒烟：python experiments/train.py --smoke --num-gpus 1 --experiment searchgym"
