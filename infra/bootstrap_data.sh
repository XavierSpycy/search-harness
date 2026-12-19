#!/bin/bash
# bootstrap_data.sh — 训练机的数据/模型/检索服务引导（分阶段、幂等、断点可续）。
#
# 用法（每阶段可单独跑，失败后修好重跑即可续上）：
#   bash infra/bootstrap_data.sh            # 全部阶段
#   bash infra/bootstrap_data.sh venv       # 仅仓库 venv（数据准备/单测用）
#   bash infra/bootstrap_data.sh models     # 模型下载 + torch_dist 转换
#   bash infra/bootstrap_data.sh data       # SearchGym 数据集 + parquet 准备
#   bash infra/bootstrap_data.sh meili      # Meilisearch 二进制 + 语料 + 建索引
#   bash infra/bootstrap_data.sh meili-start # 前台启动 Meilisearch（训练时保持运行）
#
# 可覆盖变量：
#   BASE_DIR    工作根目录（必填；需与 build_slime_env.sh 一致）
#   ENV         slime conda 环境前缀（默认 $BASE_DIR/conda-envs/slime）
#   VENV        仓库 venv 路径（默认 <本仓库>/.venv）
#   HF_ENDPOINT HuggingFace 端点（默认探测：官方 huggingface.co 优先，8s 不可达
#             退回 https://hf-mirror.com；显式指定则原样使用不探测）
#   MEILI_MASTER_KEY Meilisearch 密钥（默认 aSampleMasterKey，与 rollout 默认一致）
#
# 语料（mini-wiki）注意：官方语料由 SearchGym 的 LLM 管线生成，不在任何公开
# 数据集仓库里。三选一：
#   1) 从已有机器拷贝 22MB（最省）：
#      scp old:$BASE_DIR/SearchGym-main/mini-wiki/outputs/wiki/wiki_with_urls.json \
#          $BASE_DIR/SearchGym-main/mini-wiki/outputs/wiki/
#   2) 官方管线重新生成（需 LLM key，见 SearchGym-main/mini-wiki/README_DATA_GENERATION.md）
#   3) 本仓库自研管线生成等价语料（--scale full，需 HARNESS_LLM_API_KEY）：
#      .venv/bin/python -m experiments.searchgym_pipeline.pipeline --scale full \
#        --output-dir $BASE_DIR/data/searchgym_generated
# meili 阶段会自动探测第 1 种路径；另外两种生成后放到同一位置即可。

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

: "${BASE_DIR:?必须设置 BASE_DIR（工作根目录，需与 build_slime_env.sh 一致）}"
ENV=${ENV:-"$BASE_DIR/conda-envs/slime"}
VENV=${VENV:-"$REPO_ROOT/.venv"}
# HF 端点探测：官方 huggingface.co 优先（正版，非镜像），短超时不可达退回
# hf-mirror（INFRA 4.3#7）；显式指定 HF_ENDPOINT 时原样使用不探测
if [[ -z "${HF_ENDPOINT:-}" ]]; then
  if curl -sf --max-time 8 https://huggingface.co/api/health -o /dev/null; then
    HF_ENDPOINT="https://huggingface.co"; echo "HF 端点：官方 huggingface.co（探测可达）"
  else
    HF_ENDPOINT="https://hf-mirror.com"; echo "HF 端点：hf-mirror.com（官方不可达，退回镜像）"
  fi
fi
MEILI_MASTER_KEY=${MEILI_MASTER_KEY:-"aSampleMasterKey"}
export BASE_DIR ENV VENV HF_ENDPOINT MEILI_MASTER_KEY
# Xet 存储后端 401（INFRA 4.3#6）：默认禁用，走经典下载路径
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
export HF_HOME="$BASE_DIR/hf-cache"

MODELS_DIR="$BASE_DIR/models"
DATA_DIR="$BASE_DIR/data"
MEILI_BIN="$BASE_DIR/meilisearch"
MEILI_DB="$BASE_DIR/meili-data"
CORPUS_DIR="$BASE_DIR/SearchGym-main/mini-wiki/outputs/wiki"
CORPUS_FILE="$CORPUS_DIR/wiki_with_urls.json"

step() { echo; echo "===== [$1] ====="; }
mkdir -p "$BASE_DIR" "$MODELS_DIR" "$DATA_DIR"

# ---------------------------------------------------------------------------
# venv：仓库轻依赖（数据准备 / 单测 / 管线）
# ---------------------------------------------------------------------------
stage_venv() {
  step "venv"
  if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV"
  fi
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q -e "$REPO_ROOT[dev,experiments]"
}

# ---------------------------------------------------------------------------
# models：Qwen2.5-3B（+Instruct 教师）+ torch_dist 转换
# ---------------------------------------------------------------------------
stage_models() {
  step "models"
  source "${CONDA_INIT:-/root/miniconda3/etc/profile.d/conda.sh}"
  conda activate "$ENV"

  for m in Qwen/Qwen2.5-3B Qwen/Qwen2.5-3B-Instruct; do
    local_dir="$MODELS_DIR/${m#*/}"
    if [[ ! -f "$local_dir/model.safetensors.index.json" ]] && \
       [[ ! -f "$local_dir/model-00001-of-00002.safetensors" ]] && \
       [[ ! -f "$local_dir/model.safetensors" ]]; then
      "$ENV/bin/hf" download "$m" --local-dir "$local_dir"
    fi
    # 校验权重真的落盘（下载管道会吞退出码，INFRA 4.3#6）
    ls "$local_dir"/*.safetensors >/dev/null || {
      echo "错误：$local_dir 缺 safetensors 权重（Xet 401？见 INFRA 4.3#6）" >&2; exit 1; }
  done

  # torch_dist 转换（单进程！见 INFRA 4.7）
  if [[ ! -f "$MODELS_DIR/Qwen2.5-3B_torch_dist/iter_0000001/model_optim_rng.pt" ]] && \
     [[ ! -d "$MODELS_DIR/Qwen2.5-3B_torch_dist/iter_0000001" ]]; then
    step "models: torch_dist 转换（单进程，约 5-10 分钟）"
    cd "$BASE_DIR/slime"
    source "scripts/models/qwen2.5-3B.sh"
    # MODEL_ARGS 去引号（"RMSNorm" 会变非法参数，INFRA 4.7#2）
    readarray -t MODEL_ARGS_CLEAN < <(printf '%s\n' "${MODEL_ARGS[@]}" | sed 's/^"//; s/"$//')
    PYTHONPATH="$BASE_DIR/Megatron-LM" python tools/convert_hf_to_torch_dist.py \
      "${MODEL_ARGS_CLEAN[@]}" \
      --hf-checkpoint "$MODELS_DIR/Qwen2.5-3B" \
      --save "$MODELS_DIR/Qwen2.5-3B_torch_dist"
  fi
}

# ---------------------------------------------------------------------------
# data：SearchGym-test-data + slime parquet
# ---------------------------------------------------------------------------
stage_data() {
  step "data"
  stage_venv
  DS="$BASE_DIR/SearchGym-test-data"
  if [[ ! -d "$DS/mini_wiki_train" ]]; then
    # 显式走 venv 的 hf CLI（stage_venv 已装好；不激活环境也能跑，避免 PATH 依赖）
    "$VENV/bin/hf" download hkuzxc/SearchGym-test-data --repo-type dataset --local-dir "$DS"
  fi
  for stage in 1 2; do
    out="$DATA_DIR/searchgym/stage${stage}/train.parquet"
    if [[ ! -f "$out" ]]; then
      "$VENV/bin/python" "$REPO_ROOT/experiments/prepare_searchgym_data.py" \
        --data-dir "$DS/mini_wiki_train" --stage "$stage" \
        --local-dir "$DATA_DIR/searchgym/stage${stage}"
    fi
  done
}

# ---------------------------------------------------------------------------
# meili：二进制 + 语料 + 建索引
# ---------------------------------------------------------------------------
# Meilisearch 二进制（stage_meili 与 meili-start 共用；幂等，tmp+mv 防半截文件）
ensure_meili_bin() {
  if [[ ! -x "$MEILI_BIN" ]]; then
    curl -fL "https://github.com/meilisearch/meilisearch/releases/download/v1.53.1/meilisearch-linux-amd64" \
      -o "$MEILI_BIN.tmp" && mv "$MEILI_BIN.tmp" "$MEILI_BIN" && chmod +x "$MEILI_BIN"
  fi
}

stage_meili() {
  step "meili"
  ensure_meili_bin

  if [[ ! -f "$CORPUS_FILE" ]]; then
    cat >&2 <<'EOF'
缺 mini-wiki 语料（wiki_with_urls.json）。三选一（见脚本头部说明）：
  1) 从已有机器拷贝：scp old:.../SearchGym-main/mini-wiki/outputs/wiki/wiki_with_urls.json
  2) 官方管线重新生成（需 LLM key）
  3) 本仓库管线生成：python -m experiments.searchgym_pipeline.pipeline --scale full
放置到 $CORPUS_FILE 后重跑本阶段。
EOF
    exit 1
  fi

  if ! curl -sf http://127.0.0.1:7700/health >/dev/null 2>&1; then
    echo "Meilisearch 未运行：请先开一个终端跑  bash infra/bootstrap_data.sh meili-start"
    echo "（或后台：nohup bash infra/bootstrap_data.sh meili-start >/dev/null 2>&1 &）"
    exit 1
  fi

  URL="http://127.0.0.1:7700"
  AUTH="Authorization: Bearer $MEILI_MASTER_KEY"
  # 幂等：索引已有文档则跳过推送
  ndocs=$(curl -s "$URL/indexes/wiki/stats" -H "$AUTH" | grep -o '"numberOfDocuments":[0-9]*' | cut -d: -f2 || true)
  if [[ -n "$ndocs" && "$ndocs" -gt 0 ]]; then
    echo "索引 wiki 已存在（$ndocs 文档），跳过。强制重建：先清 $MEILI_DB 再跑本阶段。"
    return 0
  fi
  curl -sf -X POST "$URL/indexes" -H "$AUTH" -H "Content-Type: application/json" \
    -d '{"uid":"wiki","primaryKey":"id"}' >/dev/null || true
  # access 走客户端缓存（search 时 url→全文），不依赖此配置；保留便于
  # 运维调试时按 url 过滤查询
  curl -sf -X PUT "$URL/indexes/wiki/settings/filterable-attributes" -H "$AUTH" \
    -H "Content-Type: application/json" -d '["url"]' >/dev/null
  curl -sf -X POST "$URL/indexes/wiki/documents" -H "$AUTH" \
    -H "Content-Type: application/json" --data-binary @"$CORPUS_FILE" >/dev/null
  echo "索引 wiki 就绪：$(curl -s "$URL/indexes/wiki/stats" -H "$AUTH" | head -c 200)"
}

stage_meili_start() {
  ensure_meili_bin   # 纯 driver 新机器直接 meili-start 也能先拉二进制
  exec "$MEILI_BIN" --db-path "$MEILI_DB" --master-key "$MEILI_MASTER_KEY" --http-addr 127.0.0.1:7700
}

# ---------------------------------------------------------------------------
case "${1:-all}" in
  venv) stage_venv ;;
  models) stage_models ;;
  data) stage_data ;;
  meili) stage_meili ;;
  meili-start) stage_meili_start ;;
  all) stage_venv; stage_models; stage_data; stage_meili ;;
  *) echo "未知阶段: $1（venv|models|data|meili|meili-start|all）" >&2; exit 1 ;;
esac

echo
echo "完成。训练冒烟："
echo "  cd $REPO_ROOT && python experiments/train.py --smoke --num-gpus 1 --experiment searchgym"
