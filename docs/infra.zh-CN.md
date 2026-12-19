# slime Search-R1 / SearchGym 训练基础设施手册

> 本文是**通用手册**：任何机器、任何使用者照着本文都能搭建训练环境、运行
> Search-R1 与 SearchGym 两套实验。本机专属的运维信息（密钥来源、已跑验证、
> 待办）见 `OPS.local.zh-CN.md`（已 gitignore，不进仓库）。
>
> 每条踩坑记录带分类标记：
> - **[机器特定]**：与特定云厂商/机型/网络环境有关（换机器可能不复现，但解法思路通用）
> - **[版本依赖]**：与两个包的具体版本组合有关（升级/降级任一包可能改变行为）
> - **[普遍]**：任何机器、任何版本都可能遇到的问题（必读）

## 0. 阅读约定

- 文中 `$BASE` 指数据盘挂载点；`$ENV` 指 conda 训练环境前缀
- 命令中的具体路径均为示例，按自己的布局替换
- 所有"解法"均按**通用步骤**书写

---

## 1. 架构总览

```
experiments/train.py（启动器）
  └─ 激活 conda 环境 → ray start --head → ray job submit
       └─ slime/train.py（Megatron 训练 + SGLang rollout）
            ├─ --custom-generate-function-path（多轮 <search>/<answer> rollout）
            ├─ --custom-rm-path（EM/格式或 SearchGym F1 奖励）
            ├─ 数据：slime 格式 parquet（prompt + reward_model 列）
            └─ 模型：HF checkpoint + torch_dist（--ref-load）
```

两套实验共用同一训练栈，差异只在：
| | Search-R1 | SearchGym |
|---|---|---|
| 搜索后端 | serper.dev（真实 web） | Meilisearch（本地合成语料，零 API 成本） |
| 动作空间 | `<search>` / `<answer>` | `<search>` / `<access>` / `<answer>` |
| 奖励 | EM + 格式 | token 级 F1 |
| 数据 | FlashRAG（nq/hotpotqa） | SearchGym 合成语料（现成数据集或自建管线） |

---

## 2. 版本矩阵（slime 官方 pin，勿随意改动）

| 组件 | 版本/pin | 来源 |
|---|---|---|
| Python | 3.12（conda env） | conda-forge |
| torch / torchvision / torchaudio | 2.11.0+cu129 / 0.26.0+cu129 / 2.11.0+cu129 | download.pytorch.org/whl/cu129 |
| sglang | 0.5.15.post1 @ commit 0b3bb0cb（editable + 官方 patch） | sgl-project/sglang |
| sglang-kernel / sgl-deep-gemm | 0.4.4+cu129 / 0.1.4rc1+cu129 | GitHub releases |
| sglang-router | 0.3.2 **+slime fork** | zhuzilin 发布页（断言 `'slime' in __version__`） |
| Megatron-LM | commit 1dcf0daf（+ slime megatron.patch） | NVIDIA/Megatron-LM |
| transformer_engine | 2.16.1 = meta + **cu12(302MB)** + **torch(sdist 编译)** 三包 | pypi / pypi.nvidia.com |
| FA2 | 2.8.3（社区轮子，torch2.11+cu12 专用） | lesj0610 发布页 |
| apex | commit 10417ace（--cpp_ext --cuda_ext） | NVIDIA/apex |
| torch_memory_saver (TMS) | commit 8d30c59c（zhuzilin fork，自编译 cu12） | zhuzilin/torch_memory_saver |
| flash-linear-attention | 0.4.2 | pypi |
| nvidia-modelopt | **0.37.0**（0.45+ 的 `[torch]` extra 是死的且要 numpy 2） | pypi |
| numpy / scipy | **1.26.4 / 1.17.1**（Megatron 拒 numpy 2.x） | pypi |
| nvidia-*-cu12 运行库 | cudnn 9.17.1.4、nccl 2.28.9 等（与 torch 2.11 声明一致） | pypi / pytorch cu129 索引 |
| slime | main @ 2fa9a44（editable + 官方 patch） | THUDM/slime |

---

## 3. 环境构建（通用流程）

> **本节的可执行版是 `infra/build_slime_env.sh`**（幂等分阶段，失败重跑续断点，
> 覆盖 3.1–3.5 全部步骤；GPU 架构/镜像等通过环境变量覆盖，见脚本头部）。
> 本节保留手动步骤作为"为什么这样做"的参照。环境版本快照见 `infra/slime-env.lock`。

### 3.1 conda 环境
```bash
conda create -p $ENV python=3.12 pip -c conda-forge -y
conda install -p $ENV -c conda-forge rust -y      # sglang 的 Rust 扩展需要
conda activate $ENV
```

### 3.2 CUDA 工具链：混合方案（关键设计，见 4.1）

运行时库/头文件用 pip 的 `nvidia-*-cu12` 轮子（12.9），编译器用 **12.1 nvcc**，合并成一个**自包含**的 `CUDA_HOME`。编译器 donor 自动二选一：

1. **system**：机器有完整系统 CUDA 12.x（`/usr/local/cuda` 有 nvcc、`nvvm/bin/cicc`、`include/{thrust,cub,nv,cuda/std}` 四个头目录齐全；缺任一项走 conda）——直接取材；
2. **conda**：纯 driver / 不完整工具链的机器——**不跑 conda solver**（conda-forge repodata 求解在内存受限机器上实测被 OOM kill），改为下载钉死构建的 **4 个 .conda 包**（cuda-nvcc-tools / cuda-nvcc-impl / cuda-cudart-static_linux-64 / cuda-cccl-impl，12.1.105，sha256 校验）+ `unzip`+`zstd`+`tar` 手工解包成 donor `$ENV/.cuda121-donor`。文件名在镜像站不变，可把直链域名换成任何 conda-forge 镜像（如清华）。勿用 nvidia 官方 conda 频道——无国内镜像、极慢。

关键点：`CUDA_HOME` 自包含、不依赖 PATH 注入——编译器全家桶（nvcc/ptxas/cudafe++/fatbinary/nvlink/bin2c/crt）**真实拷贝**进 `$CUDA_HOME/bin`，`nvvm` 建兄弟目录软链，并**自写 nvcc.profile**（TOP=$CUDA_HOME）。nvcc 按自身路径反推 profile/cicc（4.1#3），旧版「软链 nvcc + donor 目录塞 PATH」在缺 cicc 的机器上会报 `cicc: not found`。

```bash
# 1) CUDA 轮子全家桶（头/库合并只在阶段 2 跑一次，所有带 include/lib 的
#    cu12 轮子——含 nvtx/cufile/cusparselt/nvshmem——都必须在这里就位）
pip install nvidia-cuda-nvcc-cu12==12.9.86 nvidia-cuda-runtime-cu12 \
    nvidia-cuda-nvrtc-cu12 nvidia-cuda-cupti-cu12 nvidia-cudnn-cu12==9.17.1.4 \
    nvidia-nccl-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
    nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-nvjitlink-cu12 \
    nvidia-cufile-cu12 nvidia-cusparselt-cu12 nvidia-nvshmem-cu12 nvidia-nvtx-cu12 \
    cuda-python==12.9

# 2) 组装 CUDA_HOME（build_slime_env.sh 阶段 2 的可执行版，要点）：
SITE=$ENV/lib/python3.12/site-packages
CUDA_HOME=$ENV/cuda_home
#   合并 nvidia 轮子头/库（**排除 nvidia/cu13**：CUDA 13 残留头会盖掉 12.9 版，4.1#10）
#   12.1 头补丁：thrust/cub/cuda-std/nv 从 donor 拷贝（system: /usr/local/cuda/include；
#     conda: $ENV/targets/x86_64-linux/include）
#   driver_types.h 保留 12.9 轮子版
#   剔除 12.9 libcudadevrt.a/libcudart_static.a，donor 的 12.1 版放 lib/stubs/
#   编译器全家桶拷贝进 bin/（含 crt/），nvvm 软链，自写 nvcc.profile（TOP=$CUDA_HOME）
#   其余库建无版本号软链（libcudart.so -> libcudart.so.12 等）

# 3) 验证（阶段 2 内置）：sm_80/90 测试内核冒烟编译+链接必须通过
```

### 3.3 主体安装顺序（断点可续）

1. sglang：clone → checkout pin → `pip install -e "python[all]"`（大轮子先预下载，见 4.3）
2. torch pin：`--force-reinstall --no-deps` 三件套，`--index-url .../whl/cu129`
3. nvidia 库换血：卸载所有 `nvidia-*-cu13`，装 cu12 列表（3.2）
4. FA2 2.8.3 社区轮子（固定 SHA256）
5. flash-linear-attention==0.4.2
6. TE 三包：`pip install --no-build-isolation "transformer_engine[pytorch]==2.16.1"`（cu12 轮子从 pypi.nvidia.com 预下载；torch 包 sdist 编译 ~15min）
7. apex：源码构建 wheel（**先注释 setup.py 的 CUDA 版本硬检查**，见 4.2）
8. TMS：源码构建（`TMS_CUDA_MAJOR=12`），**装完清理 cu13 残留并强制重装**（见 4.6）
9. modelopt==0.37.0（装完**必须**重 pin numpy 1.26.4 + scipy 1.17.1）
10. sglang-router fork 轮子（断言版本带 slime 标记）
11. Megatron-LM：clone/下载 → checkout pin → `pip install -e . --no-build-isolation`（先装 setuptools<80、pybind11）
12. slime：`pip install -r requirements.txt` → `-e . --no-deps` → int4_qat 内核 → pin numpy/scipy/kernels<0.15
13. 官方 patch：sglang 4 个 + megatron 1 个（`git apply --check` 先行）
14. 终检（3.5）

### 3.4 激活钩子（自动，务必保留）
`$ENV/etc/conda/activate.d/env_vars.sh`（`:+` 空值保护：`set -u` 的 shell 里未设
LD_LIBRARY_PATH 时激活不报 unbound）：
```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/cuda_home/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

### 3.5 终检清单
按内存峰值拆成 4 个独立进程（同进程全导入在内存受限机器上会被 OOM kill；
modelopt 与 torch 同进程实测 >2GB，单独跑、被 kill 只提示不中断）：
```python
# 1/4  torch/numpy/scipy + 版本断言（~600MB 峰值）
assert torch.__version__ == "2.11.0+cu129"; assert torch.version.cuda == "12.9"
# 2/4  sglang/sglang_router/slime（~740MB）
assert 'slime' in sglang_router.__version__
# 3/4  transformer_engine/megatron.core/apex/torch_memory_saver（~790MB）
from transformer_engine.pytorch import fp8
# 4/4  modelopt.torch.opt（单独进程）
assert numpy.__version__ == "1.26.4"; assert scipy.__version__ == "1.17.1"
```

---

## 4. 踩坑手册

### 4.1 CUDA 工具链
| # | 现象 | 根因 | 解法 | 分类 |
|---|---|---|---|---|
| 1 | `pip install nvidia-cuda-nvcc-cu12` 后无 nvcc | NVIDIA 的 nvcc 轮子历代不含 nvcc/cicc 本体（只有 ptxas+头+nvvm） | 编译器用系统 nvcc；头/库用 pip 轮子 | 版本依赖 |
| 2 | nvcc 找不到头文件 | nvcc 按自身路径找 include | CUDA_HOME 自包含：nvcc 真实路径旁有 profile/include，或显式 `-I` | 普遍 |
| 3 | `cicc: not found` | nvcc 按自身路径反推 profile/cicc/crt（不走 PATH，且 12.x/13.x 版本间行为不一） | 编译器全家桶真实拷贝进 $CUDA_HOME/bin + nvvm 兄弟目录 + 自写 profile；**别**靠 PATH 塞 donor 目录 | 普遍 |
| 4 | `nvlink fatal: newer than toolkit (129 vs 121)` | 12.9 libcudadevrt 被 12.1 nvlink 拒收 | 合并 lib 里剔除 12.9 静态库，donor 的 12.1 版放 lib/stubs/（profile 会 -L 到） | 版本依赖 |
| 5 | `-lcudart` 链接失败 | pip 轮子只有带版本号 .so | lib 目录建无版本软链 | 普遍 |
| 6 | `cuda_fp16.h: nv/target not found` | 12.9 头引用新文件，pip 轮子不带 | 从 flashinfer 包内 CCCL 拷 nv/ 目录 | 版本依赖 |
| 7 | `thrust/complex.h not found` | torch 2.11 不再捆绑 thrust | 用系统 12.1 的 thrust/cub/cuda-std（**勿用** flashinfer CCCL，它要 CUDA 13 编译器） | 版本依赖 |
| 8 | `cudaGraphDeviceNode_t undefined` | 混入 12.1 driver_types.h | 合并 include 用 12.9 版 driver_types.h | 版本依赖 |
| 9 | `libstdc++: CXXABI_1.3.15 not found` | 系统 libstdc++ 过旧 | 激活钩子把 $CONDA_PREFIX/lib 放首位 | 普遍 |
| 10 | 重跑阶段 2 后 12.9 头被覆盖 | sglang 拖入 nvidia-cuda-nvcc 13.x（`nvidia/cu13/`），glob 字母序靠后会盖掉 12.9 同款头（如 crt/） | 合并循环排除 `nvidia/cu13` | 版本依赖 |
| 11 | `nvtx3/nvToolsExt.h: No such file` | 头/库合并只在阶段 2 跑一次，而 nvtx（及 cufile/cusparselt/nvshmem）原来只在阶段 5 装 | 所有带 include/lib 的 cu12 轮子提前到阶段 2 安装（阶段 5 --force-reinstall 幂等） | 版本依赖 |

### 4.2 构建链
| # | 现象 | 根因 | 解法 | 分类 |
|---|---|---|---|---|
| 1 | apex 拒 12.1 nvcc + 12.9 torch | apex 硬检查 nvcc == torch CUDA 版本 | **锚定调用行**注释 `check_cuda_torch_binary_vs_bare_metal(`（无锚全局替换会把 def 行改坏 → SyntaxError；改后 `py_compile` 护栏。12.x minor 兼容实测通过） | 版本依赖 |
| 2 | TE 报 "Could not find ... torch lib" | TE 2.16 拆三包，`--no-deps` 漏装 torch 包（仅 sdist） | 完整装 `transformer_engine[pytorch]==2.16.1` | 版本依赖 |
| 3 | 运行期 `libcudnn.so.9 not found` | 运行库在 pip 轮子目录 | 激活钩子（3.4） | 普遍 |
| 4 | TMS 构建读不到 TMS_CUDA_MAJOR | pip 子进程环境丢失变量 | 命令前缀直传 | 普遍 |
| 5 | int4_qat 装完找不到该模块 | 包名实际是 fake_int4_quant_cuda | 正常 | 版本依赖 |

### 4.3 下载
| # | 现象 | 根因 | 解法 | 分类 |
|---|---|---|---|---|
| 1 | 某些 pip 镜像 403 或大文件断流 | 部分国内镜像拒请求/不稳 | 大文件（>50MB）用官方 PyPI 或项目自有 CDN | 机器特定 |
| 2 | pytorch.org 下载极慢 | 云厂商代理限速特定域名 | 逐域实测：慢的域加 no_proxy 直连 | 机器特定 |
| 3 | 大轮子断流 | 同 1 | GitHub releases curl `-C -` 断点续传后本地装 | 普遍 |
| 4 | git clone 大仓库 index-pack 损坏 | 代理损坏 git 传输 | codeload tarball + git init 重建 | 机器特定 |
| 5 | nvidia.com 直连 404 | geo 重定向到 .cn 镜像（缺文件） | 走代理访问 .com 或查目录列表核对版本号 | 机器特定 |
| 6 | `hf download` 大权重缺失/`CAS Client Error ... 401`（且管道吞掉退出码假装成功） | HF Xet 存储后端（cas-server.xethub.hf.co）401 | `HF_HUB_DISABLE_XET=1` 走经典下载路径；下载命令**不要用管道**（`cmd | tail` 的退出码是 tail 的），事后校验 `*.safetensors` 落盘 | 普遍 |
| 7 | HF 端点选择 | 官方 huggingface.co 部分网络不可达，镜像可用但非正版 | bootstrap 脚本默认**探测**：官方优先（8s 超时），不可达退回 hf-mirror；显式 `HF_ENDPOINT` 原样使用（可强制任一） | 机器特定 |

### 4.4 运行时依赖
| # | 现象 | 根因 | 解法 | 分类 |
|---|---|---|---|---|
| 1 | Megatron 拒 numpy 2.x | 版本约束 | numpy 1.26.4 + scipy 1.17.1 | 版本依赖 |
| 2 | `import modelopt.torch` 失败 / np.long 报错 | modelopt 0.45 死 extra + numpy 2 依赖 | modelopt 0.37.0，最后重 pin numpy/scipy | 版本依赖 |
| 3 | openai 3.x 与 sglang 冲突 | sglang 锁 openai==2.6.1 | 手动 pin | 版本依赖 |
| 4 | ray worker `libcudart.so.13 not found` | TMS cu13 残留预加载钩子 | 装 cu12 版后删除 *_cu13 残留、无版本软链指 cu12（4.6） | 版本依赖 |

### 4.5 数据盘与系统盘
| # | 现象 | 根因 | 解法 | 分类 |
|---|---|---|---|---|
| 1 | 写文件 ENOSPC 但 df 有空间 | inode 配额耗尽 | `df -i` 检查；定期清 pip 缓存/构建残留 | 普遍 |
| 2 | pip 缓存吃系统盘 | 默认缓存到 ~/.cache/pip | env pip.conf 设 cache-dir 到数据盘 + TMPDIR 也指数据盘 | 普遍 |

### 4.6 TMS 专项
1. 预加载机制：TMS 通过 LD_PRELOAD 注入；slime 在 offload_train（colocate 自动开启）时给训练 worker 设 `LD_PRELOAD=<hook>.so` + `TMS_INIT_ENABLE=1`
2. cu13 残留：pypi 版是 cu13 构建；自编译 cu12 轮子装完必须删 `*_cu13.abi3.so` 并软链无版本名到 cu12，否则 ray worker 的 bash 被预加载钩子拖死
3. **region() 入口断言崩溃**：pin 版 python 在 `_with_region_config` 断言 `not tms_get_interesting_region()`，而 TMS_INIT_ENABLE=1 时 C 侧懒初始化为 True → 建 grad buffer 必崩。上游 master 已修（保存/恢复原状态）。确认构建的轮子内含修复版 entrypoint（含 `orig_interesting_region`、无该断言），装完 `--force-reinstall` 防止旧 python 回装
4. sglang 侧 hook 模式与 megatron 侧不同，勿混用

### 4.7 模型转换（convert_hf_to_torch_dist.py）
1. 单进程运行（勿 torchrun，会自动切 PP）
2. MODEL_ARGS 提取后去引号（`"RMSNorm"` 会变非法参数）
3. 依赖链完整才不挂：TE torch 扩展 → modelopt.torch（0.37）→ numpy 1.26 → 激活钩子
4. `--save` 目录下 `iter_0000001/` 为实际权重目录（`--ref-load` 指到它）

### 4.8 sglang 版本结构
- v0.5.15 入口是 `sglang.launch_server`（非 `sglang.srt.launch_server`）；`srt/` 是无 `__init__.py` 的命名空间包——勿误判克隆损坏
- 官方 patch 必须打（colocate 内存占用/权重更新端点都靠它）

---

## 5. 数据准备

### 5.1 Search-R1（FlashRAG）
```bash
python experiments/prepare_data.py \
  --local-dir $BASE/data/nq_hotpotqa_train \
  --data-sources nq,hotpotqa --max-samples 200
# schema：prompt = [{"role":"user","content": make_prefix(q)}]
#         reward_model = {"style":"rule","ground_truth":{"target":[...]}}
# HF 端点默认探测：官方可达用官方，否则自动退回 hf-mirror；
# 也可显式 HF_ENDPOINT=https://hf-mirror.com 强制镜像
```

### 5.2 SearchGym（现成数据集）
```bash
# 数据集：hf.co/datasets/hkuzxc/SearchGym-test-data（clone 或 hf-mirror resolve 下载；
# 注意 jsonl 是 Git LFS 指针，无 git-lfs 时走 resolve 端点）
python experiments/prepare_searchgym_data.py \
  --data-dir $BASE/SearchGym-test-data/mini_wiki_train \
  --stage 1 --local-dir $BASE/data/searchgym/stage1
```

### 5.3 SearchGym（自建管线，见第 8 节）
```bash
python -m experiments.searchgym_pipeline.pipeline --scale tiny \
  --output-dir $BASE/data/searchgym_generated_tiny
# 输出 stage1_train.jsonl / stage2_train.jsonl / wiki_with_urls.json
```

---

## 6. 训练运行期踩坑

| # | 现象 | 根因 | 解法 | 分类 |
|---|---|---|---|---|
| 1 | ray actor 报 CXXABI 错误 | ray 重建 worker 的 LD_LIBRARY_PATH，丢环境路径 | runtime_env.env_vars 显式注入 $ENV 的 lib 路径 | 普遍 |
| 2 | `(SGLangEngine ...)` 前缀的 CXXABI 是**非致命**警告 | sglang 捕获的 import 警告 | 别误修 | 普遍 |
| 3 | sglang 引擎 spawn 后卡死（GPU 0MiB） | colocate 强制 offload → enable_memory_saver + TMS 预加载钩子死锁（pin 组合 bug） | 显式 `--no-offload-train --no-offload-rollout`；内存紧张才开 | 版本依赖 |
| 4 | 单卡 colocate OOM（训练 57GB + 推理 20GB > 80GB） | GRPO 需 ref 模型 + Adam 状态 | `--use-stateless-adam --no-save-optim` + `--sglang-mem-fraction-static 0.25` + `--max-tokens-per-gpu 2048` | 普遍 |
| 5 | serper 400 Bad Request | 模型输出空/垃圾查询 | 空查询防护 + 错误详情打印 | 普遍 |
| 6 | 分层排查法：先 `python -m sglang.launch_server` 独立启动 + curl `/health_generate`（"fired up"），再查 ray/slime 层 | — | 别一步到位猜 | 普遍 |

---

## 7. 训练启动

```bash
# key 配在 .env（SERPER_API_KEY），scripts/env.py to-example 生成 .env.example
# 必填参数：--base / --model / --num-gpus / --conda-init（示范一次，下文示例省略）
python experiments/train.py --smoke --base $BASE --model $BASE/models/Qwen2.5-3B \
    --num-gpus 2 --conda-init $CONDA_INIT --experiment search-r1    # 冒烟
python experiments/train.py --smoke --experiment searchgym
python experiments/train.py                                        # 正式
python experiments/train.py --dry-run
```

卡数由 `--num-gpus N` 显式指定（TP=N、actor/rollout 各 N、colocate；sglang 显存占比单卡 0.25/多卡 0.7，`--sglang-mem-fraction-static` 覆盖）。实验预设：`search-r1`（lr 1e-6/kl 0.001/eps 0.2）与 `searchgym`（lr 5e-6/kl 0/eps 0.4，对齐论文）。

---

## 8. SearchGym 移植（两阶段，均已实现）

### 8.1 Phase 1：本地搜索 + 动作空间 + 奖励
- Meilisearch 服务：单二进制；index `wiki`（primaryKey id）。access 动作走**客户端缓存**（search 时 url→全文内容存入引擎，access 直接查缓存，不发服务端 filter 查询），与官方 SearchGym 客户端一致，**无需**依赖索引的 `filterable-attributes` 配置（bootstrap 仍会顺手设 `["url"]`，仅供运维调试按 url 过滤）。训练机安装/建索引/语料来源一键走 `infra/bootstrap_data.sh meili`（+ `meili-start` 起服务；语料=官方 mini-wiki 的 wiki_with_urls.json，三选一来源见脚本头部）
- 引擎：`src/search_harness/engines/search/meilisearch.py`（+access()）、`crawl/meilisearch.py`
- rollout：`experiments/slime_generate_searchgym.py`（search/access/answer、`[Doc k](url):` 与 `>>>> Page n >>>>` 观察格式、`</think>` 两段式）
- 奖励：`searchgym_f1_score`（set-based token F1 + bool 映射 + 中文字符集解析）
- **与原实现的两处刻意偏差**：网页记录用完整分块内容（原版 short_text 100 字符）；奖励为样本级（原版逐轮 token 级）

### 8.2 Phase 2：数据构造管线（干净重写）
`experiments/searchgym_pipeline/` —— **注意：SearchGym 仓库根目录无 LICENSE，未 vendor 其代码**；行为对齐论文（arXiv:2601.14615），代码/prompt 自写：

| 模块 | 职责 |
|---|---|
| `schema.py` | KG schema、值类型标签、post-abstract 关系集、千分位格式化类型 |
| `names.py` | 名字生成（LLM + 音节组合回退，**无 LLM 可跑**） |
| `nodes.py` | 五类节点构建；abstract 快照先于关系属性（8 类关系边恒 need_access） |
| `edges.py` | 正/反向边、字面量合成值节点、经验反向映射、need_access 推导 |
| `paths.py` | 简单路径 DFS（need_access / no-access 两类、跳数配额、签名去重） |
| `complex_paths.py` | 并行（数值/实体比较/异类型）+ 组合路径 |
| `llm_stages.py` | wiki 文档、QA verbalization、边可验证性过滤（命中率 ≥0.5 保留） |
| `pipeline.py` | 编排、断点续跑、三档规模（tiny/small/full）、Meilisearch 推送、URL 赋值 |

LLM 阶段走仓库 ChatCompletionsClient（任意 OpenAI 兼容端点；默认 DeepSeek，key/base_url/model 由 .env 的 `HARNESS_LLM_API_KEY` / `HARNESS_LLM_BASE_URL` / `HARNESS_LLM_MODEL` 配置）。程序化阶段可离线跑并有单测（`tests/test_searchgym_pipeline.py`）。

---

## 9. 新机器 / 训练机 setup 清单

> 仓库里只有代码和数据管线；环境、模型、语料需要按本节引导。三个可执行锚点：
> `infra/build_slime_env.sh`（环境，第 3 节的可执行版）、`infra/slime-env.lock`
> （环境版本快照，漂移诊断用）、`infra/bootstrap_data.sh`（数据/模型/检索服务）。
> 全部幂等分阶段、失败重跑即续。

### 9.1 从零引导（训练机）

```bash
# 前提：conda 可用、GitHub 可达。系统有完整 CUDA 12.x 工具链最好；没有（纯 driver
# 等）也没关系——build_slime_env.sh 自动装 conda-forge 的 12.1 编译器族
git clone git@github.com:<org>/search-harness.git && cd search-harness

# 1) 仓库轻依赖（venv：数据准备/单测/管线）
bash infra/bootstrap_data.sh venv

# 2) slime 训练环境（约半天；中断后重跑自动续）
bash infra/build_slime_env.sh
#    GPU 非 A800：CUDA_ARCHS=9.0 等覆盖（H100/H800=9.0）
#    代理限速的云机器：NO_PROXY_BYPASS=1
#    环境漂移诊断：pip freeze | diff - infra/slime-env.lock

# 3) 模型 + 数据 + Meilisearch（断点可续；hf 走镜像 + 禁 Xet，见 4.3#6）
bash infra/bootstrap_data.sh          # models / data / meili 依次执行
#    语料：优先从旧机器 scp 22MB（bootstrap 头部说明），否则官方/自研管线生成

# 4) 保持 Meilisearch 运行 + 冒烟
bash infra/bootstrap_data.sh meili-start      # 单独终端
python experiments/train.py --smoke --base $BASE_DIR --model $BASE_DIR/models/Qwen2.5-3B \
    --num-gpus 1 --conda-init $CONDA_INIT --experiment searchgym
```

### 9.2 持久盘与系统盘资产

conda 环境、源码、模型、数据、轮子、pip 缓存、Meilisearch db。
**系统盘资产**（释放即丢）：系统 CUDA 工具链（镜像自带）——丢了或换了版本也不影响：
重跑 `build_slime_env.sh` 的 cuda_home 阶段即重新组装（编译器已真实拷贝进
`$ENV/cuda_home`，不依赖系统目录）；ray 会话自动重建。

### 9.3 续跑复验

```bash
conda activate $ENV
curl -s http://127.0.0.1:7700/health          # Meilisearch 在不在（不在则 meili-start）
# 复验（必填参数同 9.1）
python experiments/train.py --smoke --base $BASE_DIR --model $BASE_DIR/models/Qwen2.5-3B \
    --num-gpus 1 --conda-init $CONDA_INIT
```

---

## 10. 已知无害警告
- `sglang requires cuda-python>=13.0, but you have 12.9.0`（官方 pin）
- `transformers 5.12.1 is incompatible with nvidia-modelopt`（训练路径不用 HF transformers）
- apex 轮子无旧式 `amp` 包（Megatron 只用 optimizers/normalization/multi_tensor_apply）
- `tifffile requires numpy>=2.1`（图像库，与训练无关）
- `deep_ep is not installed`（MoE 专用）

---

## 11. OPSD 复现（On-Policy Self-Distillation，arXiv:2601.18734）

> 与 slime 原生 `--use-opd`（外部教师 on-policy distillation，Thinking Machines Lab）**是两个方法**，勿混淆。
> OPSD：同一模型既是学生又是教师——学生只见问题，教师额外见特权上下文（标准答案/验证推理链）；在学生自己采样的轨迹上做逐 token 分布匹配，梯度只流经学生 logits；**纯蒸馏、无 RL 奖励、每条题 1 条 rollout**（GRPO 要 8 条）。主方法=全词表广义 JSD（β 混合 + 逐 token 裁剪 0.05，β=0 为 forward KL 即论文主配置）；消融变体=sampled-token 逆 KL（tinker loss，官方无裁剪）。

### 11.1 两个实现（都在 slime 内，见 experiments/opsd.py）

| | v1 `--experiment opsd-v1` | v2 `--experiment opsd-v2` |
|---|---|---|
| 目标 | sampled-token 逆 KL（论文 tinker 变体 + 自研对称裁剪） | 全词表广义 JSD（论文主方法） |
| 教师 | 外部 sglang 服务器 = **初始 checkpoint**（天然固定教师，同基座 Instruct 版即可） | 同一前向里的教师视图 = 当前权重（**dynamic teacher**；论文固定教师需 fork slime 暴露 ref 全 logits，未实现） |
| 机制 | `--custom-rm-path` 发特权视图 token 取教师 logp → post_process 存 `sample.teacher_log_probs` → `--custom-advantage-function-path` 复刻 GRPO returns + `λ·clip(d̂_t, ±c)` | `--custom-convert-samples-to-train-data-path` 把每个样本展开成学生/教师**两条标准 batch 条目**（交错、同 rollout_id）→ `--loss-type custom_loss` 复用 slime `get_responses` 切双方响应段 logits（教师侧 detach）→ β-混合 JSD + 逐 token 裁剪 |
| 显存 | 教师服务器约 +13GB（3B 级） | 无额外常驻；micro-batch 内 2× 序列 |

特权上下文：generate() 用 `sample.label["ground_truth"]` 的 question/target/path_description 构造教师 prompt（prepare_searchgym_data.py 已生成这些字段）；stage1 的 path_description 即"已验证推理链"。教师须与学生同 tokenizer（同家族）。

### 11.2 启动

```bash
# 必填参数同 §7（--base / --model / --num-gpus / --conda-init），此处省略
# v1（教师模型下载坑见 4.3：HF xet 401 → HF_HUB_DISABLE_XET=1）
python experiments/train.py --smoke --num-gpus 1 --experiment opsd-v1 \
    --opd-teacher-model $BASE/models/Qwen2.5-3B-Instruct
python experiments/train.py --smoke --num-gpus 1 --experiment opsd-v2
```

旋钮经 **env vars** 注入（slime 解析器会丢弃未知 CLI flag）：`OPSD_TINKER_CLIP`（v1 裁剪，默认 0.05，0=关）、`OPSD_JSD_BETA`（v2，默认 0）、`OPSD_JSD_TOKEN_CLIP`（v2，默认 0.05）、`OPSD_LOSS_TEMPERATURE`、`OPSD_TASK_REWARD=1`（v1 叠加 F1 任务奖励）。train.py 有对应 CLI 参数并注入 runtime_env。

### 11.3 关键机制与坑（源码级验证过的结论）

- **v1 不传 `--use-opd`**：自定义 advantage 函数在 `compute_advantages_and_returns` 里 if/elif **替换**内置估计器（loss.py:758-761），之后内置 `apply_opd_kl_to_advantages` 仍会叠加（:809-816）→ 若同时传会双重惩罚。
- **v1 的 `log_probs` 预计算前向默认被跳过**（actor.py `can_reuse_log_probs_in_loss`，`--use-opd` 是强制条件之一但会引入双重惩罚；`--get-mismatch-metrics` 强制但要绑定 `--custom-tis-function-path`，会引入 TIS 语义）→ advantage 函数用 `rollout_log_probs`（真实采样 logp，恰为逆 KL 蒙特卡洛项所需；观察块位置为 0 占位但被 loss_mask 屏蔽）。
- `teacher_log_probs` 打包**只看数据是否存在**（rollout.py:860-861），不依赖 `--use-opd`；一路 DP 拆分/序列化/GPU 转移都有专门处理（rollout.py:900-922、`_ROLLOUT_DATA_TENSOR_DTYPES`、actor.py:283-298）。
- **v2 零侵入 slime 的关键**：教师视图走标准 `tokens` 键（两条白名单 rollout.py:900-922 与 model.py:575-593 会**静默丢弃未知键**，所以不新增任何键）；学生/教师身份 = 交错排列的**奇偶位置**；教师 prompt 长度 = `total_lengths[i] − response_lengths[i]` 自然可得。
- **v2 必须固定偶数 `--micro-batch-size`**（禁用 dynamic batch）：first-fit 打包可能拆散配对；固定偶数时交错对 (2i, 2i+1) 永不跨 micro-batch 边界。配对共享 `rollout_id` 保证同 step（dp_schedule.py:147-152）。
- **v2 要求 CP=1、DP=1**（配对是位置性的）。TP=全部 GPU 时 DP 恒为 1。
- 自定义 loss 缩放契约：返回值为**全步样本的 SUM**（内置 loss 用 `sum_of_sample_mean` 同一约定），外层 `× num_microbatches / step_global_batch_size × dp` 缩放；v2 每对计两次（双方视图同 JSD 值）以对齐"对所有 batch 条目求和"的约定。`--recompute-loss-function` 勿开（checkpoint 安全）。
- 教师 logp 截取：`input_token_logprobs` 去首项（首 token 无上下文）后取 `[-response_length:]`——教师上下文须容纳特权 prompt + 完整轨迹（`--opd-teacher-context-length`），左截断不破坏对齐（响应在尾部）。
- 观察块（搜索返回文本）位置：教师照常打分、学生 logp 为 0 占位（v1）或实值（v2 训练前向），但 loss_mask=0 → 不进 loss；v2 的 JSD 同样按 loss_mask 屏蔽。

### 11.4 验证记录

- 单测 `tests/test_opsd.py`（.venv 可跑；JSD 数值对 β=0/0.5/1 手工算例 + torch/numpy 一致性；convert 2N 交错结构；裁剪/归一化语义）
- v1 冒烟：2 步 GRPO，`opd_reverse_kl ≈ 0.007` 进 advantage（纯蒸馏 rewards=0），教师服务器随训练退出被 kill
- v2 冒烟：2 步，`train/opsd_jsd ≈ 0.0071 → 0.0079`（β=0 forward KL、裁剪 0.05 内）、grad_norm ~0.77、SMOKE_EXIT=0
