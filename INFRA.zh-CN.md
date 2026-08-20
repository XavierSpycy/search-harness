# INFRA.zh-CN.md — slime Search-R1 训练基础设施完全手册

> 本文记录在 AutoDL（A800-80G，无 docker）上从零搭建 THUDM/slime RL 训练栈的完整过程。
> 目标：**任何机器、任何使用者**照着本文都能少踩坑。
>
> 每条踩坑记录带分类标记：
> - **[机器特定]**：仅与特定云厂商/机型/网络环境有关（换机器可能不复现，但解法思路通用）
> - **[版本依赖]**：与某两个包的具体版本组合有关（升级/降级任一包可能改变行为）
> - **[普遍]**：任何机器、任何版本都可能遇到的问题（必读）

## 0. 阅读约定

- 文中 `$BASE` 指持久盘挂载点（本文当前机器为 `/root/autodl-fs`，其他机器换成自己的数据盘路径即可）
- 文中 `$ENV` 指 conda 训练环境前缀（本文为 `$BASE/conda-envs/slime`）
- 命令中的具体路径均为示例，按自己的布局替换
- 所有"解法"均按**通用步骤**书写，不依赖本机特殊配置

---

## 1. 架构总览

```
experiments/train.py（启动器）
  └─ 激活 conda 环境 → ray start --head → ray job submit
       └─ slime/train.py（Megatron 训练 + SGLang rollout）
            ├─ --custom-generate-function-path slime_generate.generate
            │    多轮 <search>/<answer> rollout + serper.dev 搜索
            ├─ --custom-rm-path slime_generate.reward_func
            │    EM + 格式奖励（复用 experiments/rewards.py）
            ├─ 数据：data/nq_hotpotqa_train/train.parquet
            └─ 模型：models/Qwen2.5-3B（HF）+ Qwen2.5-3B_torch_dist（--ref-load）
```

依赖关系（训练期）：
- slime 训练循环 ← Megatron-LM（训练后端）+ SGLang（rollout 后端）
- 两个后端都依赖 torch 2.11+cu129、CUDA 12.9 头文件/库
- 搜索调用在 rollout 进程内完成（serper.dev HTTP API）

---

## 2. 版本矩阵（slime 官方 build_conda.sh 的 pin，勿随意改动）

| 组件 | 版本/pin | 来源 |
|---|---|---|
| Python | 3.12（conda env） | conda-forge |
| torch / torchvision / torchaudio | 2.11.0+cu129 / 0.26.0+cu129 / 2.11.0+cu129 | download.pytorch.org/whl/cu129 |
| sglang | 0.5.15.post1 @ commit 0b3bb0cb（editable + 官方 patch） | github sgl-project/sglang |
| sglang-kernel | 0.4.4+cu129 | github releases（docs.sglang.ai 索引指向） |
| sgl-deep-gemm | 0.1.4rc1+cu129 | 同上 |
| sglang-router | 0.3.2 **+slime fork**（zhuzilin 发布页） | 必须带 slime 标记，断言校验 |
| Megatron-LM | commit 1dcf0daf（+ slime megatron.patch） | github NVIDIA/Megatron-LM |
| transformer_engine | 2.16.1 = meta(915KB) + **cu12(302MB)** + **torch(sdist 源码编译)** 三个包 | pypi / pypi.nvidia.com |
| FA2 | 2.8.3（社区轮子，torch2.11+cu12 专用，SHA256 固定） | github lesj0610 发布页 |
| apex | commit 10417ace（--cpp_ext --cuda_ext） | github NVIDIA/apex |
| torch_memory_saver (TMS) | commit 8d30c59c（zhuzilin fork，**自编译 cu12**） | github zhuzilin/torch_memory_saver |
| flash-linear-attention | 0.4.2 | pypi |
| nvidia-modelopt | **0.37.0**（不能用 0.45+，见 4.7） | pypi |
| numpy / scipy | **1.26.4 / 1.17.1**（Megatron 拒 numpy 2.x） | pypi |
| cuda-python | 12.9（sglang 警告要 >=13，官方 pin 如此，忽略） | pypi |
| nvidia-*-cu12 运行库 | cudnn 9.16.0.29、nccl 2.31 等 | pypi / pytorch cu129 索引 |
| slime | main @ 2fa9a44（editable + 官方 patch v0.5.15.post1） | github THUDM/slime |
| Qwen2.5-3B | HF checkpoint + torch_dist 转换 | huggingface |

**pin 的由来**：全部来自 slime 官方 `build_conda.sh` / `docker/Dockerfile`，这是官方唯一验证过的组合。改动任何一项 = 自担风险。

---

## 3. 环境构建（通用流程）

### 3.1 conda 环境
```bash
conda create -p $ENV python=3.12 pip -c conda-forge -y
conda install -p $ENV -c conda-forge rust -y      # sglang 的 Rust 扩展需要
conda activate $ENV
```

### 3.2 CUDA 工具链：**混合方案**（关键设计，见 4.1）

**原则**：编译器用系统 nvcc 12.1；头文件与库用 pip 的 `nvidia-*-cu12` 轮子（12.9）；
合并成一个 `CUDA_HOME`。**不需要** conda/micromamba 安装完整 CUDA（nvidia conda 频道无国内镜像、极慢）。

```bash
# 1) 装 CUDA 轮子全家桶（任何机器通用，pip 源任选）
pip install nvidia-cuda-nvcc-cu12==12.9.86 nvidia-cuda-runtime-cu12 \
    nvidia-cuda-nvrtc-cu12 nvidia-cuda-cupti-cu12 nvidia-cudnn-cu12==9.16.0.29 \
    nvidia-nccl-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
    nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-nvjitlink-cu12 cuda-python==12.9

# 2) 组装 CUDA_HOME（头文件/库的符号链接合并，2 处路径按需替换）
SITE=$ENV/lib/python3.12/site-packages
CUDA_HOME=$ENV/cuda_home
mkdir -p $CUDA_HOME/include $CUDA_HOME/lib $CUDA_HOME/bin
for d in $SITE/nvidia/*/include; do ln -sf "$d"/* $CUDA_HOME/include/; done
for d in $SITE/nvidia/*/lib;     do ln -sf "$d"/* $CUDA_HOME/lib/;     done
ln -sf /usr/local/cuda/bin/nvcc $CUDA_HOME/bin/nvcc        # 系统 nvcc 12.1
ln -sfn $CUDA_HOME/lib $CUDA_HOME/lib64                    # torch 扩展只找 lib64

# 3) 兼容性链接（细节见 4.1）
#    - 剔除 libcudadevrt.a / libcudart_static.a
#    - thrust/cub/cuda-std 用系统 12.1 版本
#    - nv/target 从 flashinfer 的 CCCL 拷贝
#    - 库文件建无版本号软链（libcudart.so -> libcudart.so.12 等）
#    - PATH 加上 /usr/local/cuda/nvvm/bin（cicc 所在地）
```

### 3.3 主体安装顺序（与官方 build_conda.sh 一致，逐段执行可断点续跑）

1. sglang：`git clone` → checkout pin → `pip install -e "python[all]"`（大轮子先预下载，见 4.3）
2. torch pin：`pip install --force-reinstall --no-deps torch==2.11.0+cu129 torchvision==0.26.0+cu129 torchaudio==2.11.0+cu129 --index-url https://download.pytorch.org/whl/cu129`
3. nvidia 库换血：卸载所有 cu13 后缀的 `nvidia-*-cu13`，按 3.2 列表装 cu12（`--index-url .../cu129 --extra-index-url https://pypi.org/simple`）
4. FA2 2.8.3 社区轮子（固定 SHA256 URL）
5. flash-linear-attention==0.4.2
6. TE：`pip install --no-build-isolation "transformer_engine[pytorch]==2.16.1"`（cu12 轮子 302MB 从 pypi.nvidia.com 预下载；torch 扩展是 sdist 源码编译 ~15min）
7. apex：源码构建 wheel（`--build-option=--cpp_ext --cuda_ext --parallel 8`），**构建前注释掉 setup.py 的 CUDA 版本硬检查**（见 4.2）
8. TMS：源码构建 wheel（`TMS_CUDA_MAJOR=12`），**装完清理 cu13 残留并强制重装**（见 4.6）
9. modelopt==0.37.0（装完**必须**重 pin numpy 1.26.4 + scipy 1.17.1，见 4.7）
10. sglang-router fork 轮子（断言 `'slime' in __version__`）
11. Megatron-LM：clone/下载 → checkout pin → `pip install -e . --no-build-isolation`（需先装 setuptools<80、pybind11）
12. slime：`pip install -r requirements.txt` → `pip install -e . --no-deps` → int4_qat 内核 `pip install .` → pin numpy/scipy/kernels<0.15
13. 官方 patch：sglang 4 个 + megatron 1 个（`docker/patch/v0.5.15.post1/`，`git apply --check` 先行）
14. 终检（见 3.4）

### 3.4 激活钩子（自动，务必保留）

`$ENV/etc/conda/activate.d/env_vars.sh`：
```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/cuda_home/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```
作用：cudnn/nccl 运行库可见；conda 自带新 libstdc++ 优先于系统旧版（否则 CXXABI 报错）。

### 3.5 终检清单
```python
assert torch.__version__ == "2.11.0+cu129"; assert torch.version.cuda == "12.9"
import sglang, sglang_router, transformer_engine, transformer_engine_torch
import megatron.core, apex, torch_memory_saver, slime
from transformer_engine.pytorch import fp8; import modelopt.torch.opt
assert 'slime' in sglang_router.__version__
assert numpy.__version__ == "1.26.4"; assert scipy.__version__ == "1.17.1"
```

---

## 4. 踩坑手册（按阶段）

### 4.1 CUDA 工具链（普遍）
| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| 1 | `pip install nvidia-cuda-nvcc-cu12` 后没有 nvcc 可用 | **[版本依赖]** NVIDIA 的 nvcc pip 轮子历代都**不含 nvcc/cicc 编译器本体**（只有 ptxas+头文件+nvvm） | 编译器用系统 CUDA 的 nvcc（或 NVIDIA 官方 deb `cuda-nvcc-12-9_*.deb`，注意 deb 内 nvcc 按 `/usr/local/cuda-12.9` 绝对路径打包）；头文件/库用 pip 轮子 |
| 2 | nvcc 找不到头文件 | nvcc 按**自身真实路径**找 include，且只在合并模式走 nvvm | CUDA_HOME 合并目录 + 让 nvcc 的真实路径旁有 include（符号链接），或编译命令显式 `-I` |
| 3 | `sh: 1: cicc: not found`（`-c` 分离编译模式） | cicc 在 `/usr/local/cuda/nvvm/bin/`，且 nvcc **裸调 cicc 走 PATH** | 把 nvvm/bin 加入 PATH |
| 4 | `nvlink fatal: ... newer than toolkit (129 vs 121)` | 12.9 的 `libcudadevrt.a` 被 12.1 的 nvlink 拒收 | CUDA_HOME/lib 里**剔除** libcudadevrt.a/libcudart_static.a（编译器侧组件留给 12.1） |
| 5 | `-lcudart: cannot find` 链接失败 | pip 轮子只有带版本号 .so（libcudart.so.12），链接器要无版本名 | lib 目录建无版本软链（libcudart.so → libcudart.so.12，cublas/cudnn/nccl 同） |
| 6 | `cuda_fp16.h: nv/target not found` | 12.9 头引用新文件，pip 轮子不带 | 从 flashinfer 包内 CCCL（`flashinfer/data/cccl/libcudacxx/include/nv/`）整目录拷入合并 include |
| 7 | `thrust/complex.h not found` | torch 2.11 轮子不再捆绑 thrust | 用**系统 CUDA 12.1 的** thrust/cub/cuda-std 链接进合并 include（**不要**用 flashinfer 的 CCCL——它要求 CUDA 13 编译器，报 "headers are incompatible"） |
| 8 | `cudaGraphDeviceNode_t undefined` | 混入了 12.1 的 driver_types.h | 合并 include 里 driver_types.h 必须用 12.9 版（源自 cuda_runtime 轮子） |
| 9 | `libstdc++: CXXABI_1.3.15 not found`（conda 环境） | 系统 libstdc++ 过旧，加载 conda libicu 时失败 | 激活钩子把 `$CONDA_PREFIX/lib` 放 LD_LIBRARY_PATH 首位（见 3.4） |

### 4.2 构建链
| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| 1 | apex 报 "Cuda extensions ... does not match ... Pytorch binaries ... 12.9" | **[版本依赖]** apex 硬检查 nvcc 版本 == torch 编译版本 | 注释 setup.py 的 `check_cuda_torch_binary_vs_bare_metal`（12.x minor 兼容，sm_80 实测通过） |
| 2 | TE 装完 `Could not find shared object file for Transformer Engine torch lib` | **[版本依赖]** TE 2.16 拆成 3 包：meta(915KB)+cu12(302MB)+**torch**；`--no-deps` 会漏装 torch 包；且 torch 包只有 sdist（源码编译） | 完整装 `transformer_engine[pytorch]==2.16.1`（别用 --no-deps）；编译需要已装好的 cu12 内核轮子 |
| 3 | `libcudnn.so.9 / libcudnn_graph.so.9 not found`（运行期） | 运行库在 pip 轮子目录，不在默认搜索路径 | 激活钩子（3.4） |
| 4 | TMS 构建读不到 TMS_CUDA_MAJOR | pip 子进程环境丢失部分变量 | `TMS_CUDA_MAJOR=12 pip wheel ...` 前缀直传 |
| 5 | int4_qat 装完找不到 `int4_qat` 模块 | 包名实际是 `fake_int4_quant_cuda` | 正常，别找错名 |

### 4.3 下载（普遍 + 机器特定混合）
| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| 1 | 某些 pip 镜像 403 或大文件断流 | **[机器特定]** 阿里云镜像拒请求；清华源对大文件不稳 | 小文件可用清华（快）；**大文件（>50MB）一律官方 PyPI 或项目自有 CDN** |
| 2 | pytorch.org 下载极慢（0.2MB/s） | **[机器特定]** 云厂商代理对部分域名限速 | pytorch/pypi/nvidia 域加 no_proxy 直连；github release 走代理反而快——**逐域实测再定** |
| 3 | sglang-kernel(671MB) 等大轮子断流 | 同 1 | 从 GitHub releases（15MB/s）curl 断点续传（`-C -`）后本地安装 |
| 4 | git clone 大仓库 `fetch-pack: invalid index-pack` | **[机器特定]** 代理损坏 git 传输 | codeload tarball（`https://codeload.github.com/<org>/<repo>/tar.gz/<commit>`）+ `git init` 重建仓库 |
| 5 | developer.download.nvidia.com 直连 404 | **[机器特定]** geo 重定向到 .cn 镜像（缺文件） | 走代理访问 .com；或查 .com 目录列表确认文件名（版本号差一个补丁都会 404） |

### 4.4 运行时依赖
| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| 1 | Megatron `AssertionError: does not support numpy 2.x` | **[版本依赖]** | numpy==1.26.4 + scipy==1.17.1（scipy 1.18+ 也依赖 numpy 2） |
| 2 | `import modelopt.torch` 失败 / np.long 报错 | **[版本依赖]** modelopt 0.45 的 `[torch]` extra 是死的且要 numpy 2；0.37 才兼容 numpy 1.x | modelopt==0.37.0；**其依赖会拉 numpy 2.5，必须在最后重 pin numpy 1.26.4** |
| 3 | openai 3.x 与 sglang 冲突 | **[版本依赖]** sglang 锁 openai==2.6.1 | 手动 pin |
| 4 | ray worker 起不来：`bash: libcudart.so.13 not found` | **[版本依赖]** TMS/深 gemm 的 cu13 预加载钩子残留（LD_PRELOAD 注入 bash 时挂掉） | 装自编译 cu12 版 TMS 后**删除所有 *_cu13 残留 .so**，无版本名软链指向 cu12（见 4.6） |

### 4.5 数据盘与系统盘（普遍，云上尤其重要）
| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| 1 | 写文件报 ENOSPC 但 df 显示有空间 | **inode 配额耗尽**（本机数据盘 20 万文件上限） | `df -i` 检查；定期清 pip 缓存（http-v2 目录）、构建残留；conda gcc 头文件树是大户，避免在 inode 受限盘上频繁重装 |
| 2 | pip 缓存吃掉系统盘 | pip 默认缓存到 `~/.cache/pip` | env pip.conf 设 `cache-dir` 到数据盘 + `TMPDIR` 也指数据盘（torch 解包需 ~8GB 临时空间） |

### 4.6 TMS 专项（版本依赖，坑最多）
1. **预加载机制**：TMS 通过 LD_PRELOAD 注入子进程；slime 在 `offload_train`（`--colocate` 自动开启）时给训练 worker 设 `LD_PRELOAD=<hook>.so` + `TMS_INIT_ENABLE=1`
2. **cu13 残留**：pypi 版 TMS 是 cu13 构建；装自编译 cu12 轮子后必须 `rm -f *_cu13.abi3.so` 并把无版本名软链到 cu12，否则 ray 的 worker bash 直接被预加载钩子拖死
3. **region() 入口断言崩溃**：pin 版本的 python entrypoint 在 `_with_region_config` 入口断言 `not tms_get_interesting_region()`，而 TMS_INIT_ENABLE=1 时 C 侧懒初始化为 True → megatron 建 grad buffer 时必崩。**上游 master 已修复**（保存/恢复原状态、去掉入口断言）。解法：构建 TMS 轮子后确认 wheel 内 entrypoint.py 是修复版（含 `orig_interesting_region`、无该 assert）；若不是，从源码 tarball 重建。装完 `--force-reinstall` 覆盖，防止后续别的依赖把旧 python 装回来
4. **hook 模式**：megatron 侧用 region/disable 语义；sglang 侧用 preload + `cuda_graph()`——不要混用

### 4.7 模型转换（convert_hf_to_torch_dist.py）
1. **单进程运行**（勿 torchrun，会自动切 PP）
2. 模型脚本 MODEL_ARGS 提取后**去掉引号**（`--normalization "RMSNorm"` 引号会作为字面量传给 argparse 报 invalid choice）
3. 依赖链完整才不挂：TE torch 扩展 → modelopt.torch（0.37）→ numpy 1.26 → 激活钩子（libcudnn_graph）
4. 转换输出：`--save` 目录下 `iter_0000001/` 为实际权重目录（`--ref-load` 指到它）

### 4.8 sglang 版本结构（版本依赖）
- v0.5.15.post1 把入口从 `sglang.srt.launch_server` **移到 `sglang.launch_server`**；`sglang/srt/` 是**无 `__init__.py` 的命名空间包**——不要误判为克隆损坏
- 官方 patch 必须打（colocate 的内存占用端点、权重更新端点都靠它）

---

## 5. 数据准备
```bash
python experiments/prepare_data.py \
  --local-dir $BASE/data/nq_hotpotqa_train \
  --data-sources nq,hotpotqa --max-samples 200
# schema：prompt = [{"role":"user","content": make_prefix(q)}]（<think> 优先的 Search-R1 模板）
#         reward_model = {"style":"rule","ground_truth":{"target":[...]}}
# HF 不稳时：HF_ENDPOINT=https://hf-mirror.com
```

## 6. 训练运行期踩坑（冒烟实测）

| # | 现象 | 根因 | 解法 | 分类 |
|---|---|---|---|---|
| 1 | ray worker 起不来：`bash: libcudart.so.13 not found` | TMS cu13 残留预加载钩子 | 清理见 4.6 | 版本依赖 |
| 2 | ray actor 报 CXXABI 错误 | ray 会重建 worker 的 LD_LIBRARY_PATH，丢失 conda 环境路径 | train.py 的 runtime_env.env_vars 显式注入 `$ENV/cuda_home/lib:$ENV/lib` | 普遍 |
| 3 | 注意：CXXABI 报错若出现在 `(SGLangEngine ...)` 前缀行是**非致命**的（sglang 捕获的 import 警告），job 会继续 | — | 别被误导去修它 | 普遍 |
| 4 | sglang 引擎 spawn 后卡死（detokenizer 空转，GPU 0 MiB） | `--colocate` 强制 `offload_rollout` → sglang `enable_memory_saver=True` → TMS 预加载钩子在 spawn 子进程里死锁（pin 组合 bug） | train.py 显式 `--no-offload-train --no-offload-rollout`；内存紧张时才开 offload（开之前先验证 TMS 版本组合） | 版本依赖 |
| 5 | 单卡 colocate OOM（megatron 57GB + sglang 20GB > 80GB） | GRPO 需 ref 模型 + Adam 状态 | `--use-stateless-adam --no-save-optim`（省 ~12GB）+ `--sglang-mem-fraction-static 0.25` + `--max-tokens-per-gpu 2048` | 普遍 |
| 6 | serper 搜索 400 Bad Request | 模型输出的 `<search>` 内容为空/垃圾 | serper_search 加空查询防护（返回空结果块）+ 错误详情打印 | 普遍 |
| 7 | 独立验证方法：先用 `python -m sglang.launch_server` 独立启动（**注意 v0.5.15 入口是 `sglang.launch_server` 而非 `sglang.srt.launch_server`**）+ curl `/health_generate` 确认 "fired up"，再怀疑 ray/slime 层 | — | 分层排查，别一步到位 | 普遍 |

## 7. 训练启动
```bash
# SERPER_API_KEY 配在 .env（scripts/env.py to-example 生成 .env.example）
python experiments/train.py --smoke               # 冒烟：4×4=16 样本，2 次 GRPO，无存档
python experiments/train.py                       # 正式：32×8=256，num-rollout 3000，save-interval 20
python experiments/train.py --dry-run             # 只看命令不执行
```

### 卡数自适应
`--num-gpus N`：TP=N、actor/rollout 各 N 卡、colocate；sglang 显存占比单卡 0.35 / 多卡 0.7（`--sglang-mem-fraction-static` 覆盖）。

| 卡数 | 适用 | 说明 |
|---|---|---|
| 1×A800-80G | 冒烟 + 3B 正式训练 | 3B 完全够；慢 1.5-2 倍但成本减半 |
| 2×A800-80G | 3B 快速迭代 | TP=2，官方示例配置 |
| 4+ | 更大模型 | `global_batch = rollout_batch × n_samples` 约束不变 |

---

## 8. 新机器 / 释放实例后续跑清单

**持久盘上的资产**（释放不丢）：conda 环境、全部源码、模型、数据、轮子、缓存。
**系统盘上的资产**（释放即丢，需重建）：

1. 系统 CUDA 12.1（镜像自带）→ 重做 3.2 的 CUDA_HOME 组装（5 分钟）
2. `/usr/local/cuda-12.9`（备用 nvcc，非必需）
3. ray 会话（自动重建）

续跑步骤：
```bash
conda activate $ENV                      # 环境在数据盘
python experiments/train.py --smoke      # 直接复验
```

---

## 9. 已知无害警告
- `sglang requires cuda-python>=13.0, but you have 12.9.0`（官方 pin）
- `transformers 5.12.1 is incompatible with nvidia-modelopt`（训练路径不用 HF transformers）
- apex 轮子无旧式 `amp` 包（Megatron 只依赖 optimizers/normalization/multi_tensor_apply）
- `tifffile requires numpy>=2.1`（图像库，与训练无关）
- `deep_ep is not installed`（MoE 专用，dense 模型不需要）

## 10. SearchGym 移植（Phase 1 已完成）

SearchGym（arXiv:2601.14615）的等价移植：合成语料 + Meilisearch 本地检索 + Search/Access 动作空间 + F1 奖励。

| 组件 | 实现 | 状态 |
|---|---|---|
| Meilisearch 服务 | `$BASE/meilisearch`（v1.53.1 单二进制），index `wiki`，master key aSampleMasterKey；**需设 `filterable-attributes: ["url"]`**（access 动作按 url 查全文） | ✅ 冒烟通过 |
| 语料 | SearchGym 仓库 tarball 自带 `mini-wiki/outputs/wiki/wiki_with_urls.json`（2966 文档，字段 title/abstract/content/url/id） | ✅ |
| 检索引擎 | `src/search_harness/engines/search/meilisearch.py`（MeiliSearchEngine + access()）、`crawl/meilisearch.py`（MeiliCrawlEngine） | ✅ 56/56 测试 |
| 训练数据 | `hkuzxc/SearchGym-test-data`（hf-mirror clone；**jsonl 是 Git LFS 指针，无 git-lfs 时用 `hf-mirror.com/datasets/.../resolve/main/<path>` 直接下载**）；stage1 31k / stage2 25k 条 | ✅ |
| 数据转换 | `experiments/prepare_searchgym_data.py`（stage jsonl → slime parquet，system prompt 内置避免依赖 slime 环境） | ✅ |
| rollout | `experiments/slime_generate_searchgym.py`（search/access/answer 动作、`[Doc k](url):` 与 `>>>> Page n >>>>` 观察格式、stop 标签含 `</think>` 的两段式生成） | ✅ 冒烟通过 |
| 奖励 | `searchgym_f1_score`（set-based token F1 + bool_mapping True/False→yes/no + 中文字符集解析） | ✅ 单测 |
| 训练预设 | `train.py --experiment searchgym`（lr 5e-6、kl 0.0、eps-clip 0.4、n_samples 8，对齐论文） | ✅ |

**与原文的两处刻意偏差**（复现时注意）：
1. 原文 AgentMemory 对网页记录用 short_text（100 字符）重建上下文，本移植用**完整分块内容**（更符合其 "full document inspection" 语义；如需严格对齐改 `_access_observation`）
2. 原文按**每轮**计算 F1 奖励（token 级），slime 的 custom-rm 是**样本级**奖励（整个响应共享 advantage）——首版移植取样本级近似

已知小问题（非致命）：slime 的 server_control 对 sglang `/v1/loads` 端点 500（版本细节，不影响训练）。

## 11. 待办 / 扩展计划
- [ ] SearchGym Phase 2：mini-wiki 数据构造管线移植（KG 合成→文档生成→可验证过滤→verbalization，`mini-wiki/scripts/`）
- [ ] SearchGym 正式训练 + 对指标（mini_wiki_test + HotpotQA/TriviaQA 基准）
- [ ] 复现 slime examples 的其他方法：`on_policy_distillation`（OPD）、multi_agent、retool、fully_async、coding_agent_rl
- [ ] OPD：train.py 增加 `--use-opd` 参数组（sglang/megatron 两种教师模式）
