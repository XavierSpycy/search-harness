"""Launch slime Search-R1 training from this repo.

The launcher activates the slime conda env, restarts a local Ray head,
and submits slime's ``train.py`` with this repo's custom generate/reward
functions (``experiments/slime_generate.py``).

Machine/model paths are always explicit. Smoke run (2 GRPO iterations,
<30 min once the env is built):

    python experiments/train.py --smoke --base /path/to/base --num-gpus 2 \
        --model /path/to/base/models/Qwen2.5-3B \
        --conda-init /path/to/conda.sh

Full run (3000 rollouts, saves checkpoints): same flags without --smoke.

OPSD presets (SearchGym data + local Meilisearch; see experiments/opsd.py),
required flags as above plus:

    # v1: sampled-token reverse KL + clipped, self-teacher server
    --experiment opsd-v1 --opd-teacher-model $BASE/models/Qwen2.5-3B-Instruct

    # v2: full-vocabulary generalized JSD via slime custom loss
    --experiment opsd-v2
"""

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SMOKE = {
    "rollout_batch_size": 4,
    "n_samples_per_prompt": 4,
    "num_rollout": 2,
    "rollout_max_response_len": 512,
    "max_tokens_per_gpu": 2048,
    "save_interval": None,
}

FULL = {
    "rollout_batch_size": 32,
    "n_samples_per_prompt": 8,
    "num_rollout": 3000,
    "rollout_max_response_len": 512,
    "max_tokens_per_gpu": 9216,
    "save_interval": 20,
}

# Per-experiment overrides (SearchGym stage presets follow their paper
# configs: n_samples 8, lr 5e-6, eps_clip 0.4, kl_ctl 0.0)
EXPERIMENTS = {
    "search-r1": {
        "custom_generate": "slime_generate.generate",
        "custom_rm": "slime_generate.reward_func",
        "data_suffix": "nq_hotpotqa_train/train.parquet",
        "n_samples_per_prompt": 8,
        "lr": "1e-6",
        "kl_coef": "0.001",
        "eps_clip": "0.2",
        "eps_clip_high": "0.28",
    },
    "searchgym": {
        "custom_generate": "slime_generate_searchgym.generate",
        "custom_rm": "slime_generate_searchgym.reward_func",
        "data_suffix": "data/searchgym/stage1/train.parquet",
        "n_samples_per_prompt": 8,
        "lr": "5e-6",
        "kl_coef": "0.0",
        "eps_clip": "0.4",
        "eps_clip_high": "0.4",
    },
    # OPSD (On-Policy Self-Distillation, arXiv:2601.18734) on the SearchGym
    # rollout — see experiments/opsd.py. Both variants are pure distillation
    # by default (no task reward); v1 can add F1 via --opsd-task-reward.
    "opsd-v1": {
        # sampled-token reverse KL with symmetric clipping: teacher = the
        # model's own initial checkpoint on an external sglang server
        # (naturally a fixed teacher).
        "custom_generate": "slime_generate_searchgym.generate",
        "custom_rm": "opsd.reward_func",
        "custom_reward_post_process": "opsd.post_process_rewards",
        "custom_advantage": "opsd.clipped_grpo_opd_advantage",
        "data_suffix": "data/searchgym/stage1/train.parquet",
        "n_samples_per_prompt": 8,
        "lr": "5e-6",
        "kl_coef": "0.0",
        "eps_clip": "0.4",
        "eps_clip_high": "0.4",
        "opd_type": "sglang",
    },
    "opsd-v2": {
        # full-vocabulary generalized JSD (the paper's main objective): both
        # views ride in one micro-batch, no teacher server, dynamic teacher.
        "custom_generate": "slime_generate_searchgym.generate",
        "custom_rm": "slime_generate_searchgym.reward_func",
        "custom_convert": "opsd.convert_samples_to_train_data",
        "loss_type": "custom_loss",
        "custom_loss": "opsd.opsd_custom_loss",
        "data_suffix": "data/searchgym/stage1/train.parquet",
        "n_samples_per_prompt": 8,
        "lr": "5e-6",
        "kl_coef": "0.0",
        "eps_clip": "0.4",
        "eps_clip_high": "0.4",
        "micro_batch_size": 4,
    },
}


def parse_model_args(script: Path):
    """Extract the MODEL_ARGS=(...) block from a slime model script."""
    text = script.read_text()
    match = re.search(r"MODEL_ARGS=\(\s*(.*?)\s*\)", text, re.DOTALL)
    if not match:
        raise SystemExit(f"cannot find MODEL_ARGS in {script}")
    args = []
    for line in match.group(1).splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            args.append(line)
    return args


def build_train_args(args, paths, model_args):
    """Assemble the argument list for slime's train.py."""
    exp = EXPERIMENTS[args.experiment]
    train_args = [
        "--actor-num-nodes", "1",
        "--actor-num-gpus-per-node", str(args.num_gpus),
        "--rollout-num-gpus", str(args.num_gpus),
        "--colocate",
        # TMS offload is disabled by default: it deadlocks sglang's startup in
        # this pinned combo (enable_memory_saver + spawn) and is only needed
        # when memory is tight. Re-enable with --offload-train/--offload-rollout
        # via --train-extra-args if needed.
        "--no-offload-train",
        "--no-offload-rollout",
        *model_args,
        "--hf-checkpoint", str(paths["model"]),
        "--ref-load", str(paths["ref_load"]),
    ]
    if args.save_interval:
        train_args += ["--save", str(paths["save"]), "--save-interval", str(args.save_interval)]

    mem_fraction = args.sglang_mem_fraction_static or (0.25 if args.num_gpus == 1 else 0.7)
    train_args += [
        "--prompt-data", str(paths["data"]),
        "--input-key", "prompt",
        "--label-key", "reward_model",
        "--apply-chat-template",
        "--rollout-shuffle",
        "--num-rollout", str(args.num_rollout),
        "--rollout-batch-size", str(args.rollout_batch_size),
        "--n-samples-per-prompt", str(args.n_samples_per_prompt),
        "--global-batch-size", str(args.rollout_batch_size * args.n_samples_per_prompt),
        "--rollout-max-response-len", str(args.rollout_max_response_len),
        "--rollout-temperature", "1",
        # GRPO
        "--advantage-estimator", "grpo",
        "--use-kl-loss", "--kl-loss-coef", exp["kl_coef"],
        "--kl-loss-type", "low_var_kl",
        "--entropy-coef", "0.0",
        "--eps-clip", exp["eps_clip"],
        "--eps-clip-high", exp["eps_clip_high"],
        # optimizer
        "--optimizer", "adam",
        "--use-stateless-adam",
        "--no-save-optim",
        "--lr", exp["lr"],
        "--lr-decay-style", "constant",
        "--weight-decay", "0.01",
        "--adam-beta1", "0.9",
        "--adam-beta2", "0.98",
        # parallelism / perf
        "--tensor-model-parallel-size", str(args.num_gpus),
        "--sequence-parallel",
        "--pipeline-model-parallel-size", "1",
        "--context-parallel-size", "1",
        "--expert-model-parallel-size", "1",
        "--expert-tensor-parallel-size", "1",
        "--recompute-granularity", "full",
        "--recompute-method", "uniform",
        "--recompute-num-layers", "1",
        # sglang
        "--rollout-num-gpus-per-engine", str(args.num_gpus),
        "--sglang-mem-fraction-static", str(mem_fraction),
        # misc
        "--attention-dropout", "0.0",
        "--hidden-dropout", "0.0",
        "--accumulate-allreduce-grads-in-fp32",
        "--attention-softmax-in-fp32",
        "--attention-backend", "flash",
        # this repo's custom rollout function
        "--custom-generate-function-path", exp["custom_generate"],
        "--custom-rm-path", exp["custom_rm"],
    ]
    # OPSD wiring (experiments/opsd.py)
    if exp.get("custom_reward_post_process"):
        train_args += ["--custom-reward-post-process-path", exp["custom_reward_post_process"]]
    if exp.get("custom_advantage"):
        # NOTE: --use-opd is deliberately NOT passed: our custom advantage
        # function applies the clipped reverse-KL itself; the built-in OPD
        # penalty would double-count on top of it.
        train_args += [
            "--custom-advantage-function-path", exp["custom_advantage"],
            "--opd-kl-coef", str(args.opd_kl_coef),
        ]
    if exp.get("opd_type") == "sglang":
        train_args += ["--rm-url", f"http://127.0.0.1:{args.opd_teacher_port}/generate"]
    if exp.get("custom_convert"):
        train_args += ["--custom-convert-samples-to-train-data-path", exp["custom_convert"]]
    if exp.get("loss_type"):
        train_args += ["--loss-type", exp["loss_type"], "--custom-loss-function-path", exp["custom_loss"]]
    # batch packing: dynamic first-fit by default; OPSD v2 needs a fixed EVEN
    # micro-batch size so interleaved student/teacher pairs never straddle a
    # micro-batch boundary.
    if exp.get("micro_batch_size"):
        train_args += ["--micro-batch-size", str(exp["micro_batch_size"])]
    else:
        train_args += [
            "--use-dynamic-batch-size",
            "--max-tokens-per-gpu", str(args.max_tokens_per_gpu),
        ]
    if args.sglang_attention_backend:
        train_args += ["--sglang-attention-backend", args.sglang_attention_backend]
    return train_args


def _kill_process_group(proc):
    """Terminate a detached process group (SIGTERM, then SIGKILL)."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=60)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def launch_teacher_server(args, paths, activate):
    """Start the OPSD v1 self-teacher sglang server (the model's initial
    checkpoint = naturally a fixed teacher) and wait for /health_generate."""
    gpu = args.opd_teacher_gpu if args.opd_teacher_gpu is not None else args.num_gpus - 1
    mem = args.opd_teacher_mem_fraction or (0.25 if args.num_gpus > 1 else 0.12)
    port = args.opd_teacher_port
    log = Path(args.base) / "opd_teacher.log"
    cmd = (
        f"{activate} && CUDA_VISIBLE_DEVICES={gpu} "
        "python3 -m sglang.launch_server "
        f"--model-path {shlex.quote(args.opd_teacher_model)} "
        f"--host 0.0.0.0 --port {port} --tp 1 "
        "--chunked-prefill-size 4096 "
        f"--mem-fraction-static {mem} "
        f"--context-length {args.opd_teacher_context_length} "
        f"> {shlex.quote(str(log))} 2>&1"
    )
    print(f"[train] launching teacher server (gpu {gpu}, :{port}, mem {mem}, log {log})")
    proc = subprocess.Popen(["bash", "-lc", cmd], cwd=str(paths["slime"]), start_new_session=True)
    deadline = time.time() + 900
    while time.time() < deadline:
        health = subprocess.run(
            ["curl", "-sf", f"http://127.0.0.1:{port}/health_generate"], capture_output=True
        )
        if health.returncode == 0:
            print(f"[train] teacher server ready (pid {proc.pid})")
            return proc
        if proc.poll() is not None:
            tail = "\n".join(log.read_text(encoding="utf-8").splitlines()[-20:]) if log.exists() else ""
            raise SystemExit(f"teacher server exited early (log: {log}):\n{tail}")
        time.sleep(5)
    _kill_process_group(proc)
    raise SystemExit(f"teacher server not ready within 900s (log: {log})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="2 GRPO iterations, no checkpoints")
    parser.add_argument("--experiment", choices=list(EXPERIMENTS), default="search-r1",
                        help="preset: data path, custom generate/reward module, GRPO hyperparams")
    parser.add_argument("--data", default=None, help="training parquet (default: preset-specific)")
    parser.add_argument("--num-rollout", type=int, default=None)
    parser.add_argument("--rollout-batch-size", type=int, default=None)
    parser.add_argument("--n-samples-per-prompt", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None, help="0/None disables checkpoints")
    parser.add_argument("--num-gpus", type=int, required=True)
    parser.add_argument("--base", required=True, help="persistent dir holding slime/, models/, data/")
    parser.add_argument("--model", required=True, help="HF checkpoint path（如 $BASE/models/Qwen2.5-3B）")
    parser.add_argument("--ref-load", default=None,
                        help="Megatron 转换后的 ref checkpoint（默认 <model>_torch_dist）")
    parser.add_argument("--model-script", default=None,
                        help="slime 模型脚本（默认 scripts/models/<模型名>.sh）")
    parser.add_argument("--env-kind", choices=["conda", "micromamba"], default="conda",
                        help="how the slime env is activated (conda by default)")
    parser.add_argument("--conda-init", required=True)
    parser.add_argument("--env-name", default=None,
                        help="conda env path/name（默认 base/conda-envs/slime；micromamba 必填）")
    parser.add_argument("--micromamba-bin", default=None)
    parser.add_argument("--serper-api-key", default=None, help="or SERPER_API_KEY env var")
    parser.add_argument("--sglang-attention-backend", default=None, help="e.g. triton if flashinfer fails on sm_80")
    parser.add_argument("--sglang-mem-fraction-static", type=float, default=None,
                        help="sglang 显存占比（默认：单卡 0.35，多卡 0.7）")
    # ---- OPSD v1 (self-teacher server) ----
    parser.add_argument("--opd-kl-coef", type=float, default=1.0,
                        help="v1 逆 KL 罚项系数 λ（advantage 上叠加 λ·clip(d̂)）")
    parser.add_argument("--opd-teacher-model", default=None,
                        help="v1 教师模型 HF 路径（同一基座的 Instruct 版即可，天然固定教师；"
                             "须与学生同 tokenizer）")
    parser.add_argument("--opd-teacher-port", type=int, default=13141)
    parser.add_argument("--opd-teacher-gpu", type=int, default=None,
                        help="教师服务器所在 GPU（默认最后一块；单卡时与训练共用）")
    parser.add_argument("--opd-teacher-mem-fraction", type=float, default=None,
                        help="教师服务器显存占比（默认：多卡 0.25，单卡 0.12）")
    parser.add_argument("--opd-teacher-context-length", type=int, default=32768,
                        help="教师服务器上下文长度（须容纳特权 prompt+完整 rollout 轨迹）")
    # ---- OPSD knobs (injected as env vars; slime drops unknown CLI flags) ----
    parser.add_argument("--opsd-tinker-clip", type=float, default=0.05,
                        help="v1 逐 token 对称裁剪幅度（0=关）")
    parser.add_argument("--opsd-jsd-beta", type=float, default=0.0,
                        help="v2 JSD 混合权重（0=forward KL，1=reverse KL）")
    parser.add_argument("--opsd-jsd-token-clip", type=float, default=0.05,
                        help="v2 逐 token JSD 上限裁剪（0=关）")
    parser.add_argument("--opsd-loss-temperature", type=float, default=1.0,
                        help="v2 双方分布的 softmax 温度")
    parser.add_argument("--opsd-task-reward", action="store_true",
                        help="v1 在纯蒸馏上叠加 SearchGym F1 任务奖励")
    parser.add_argument("--no-restart-ray", action="store_true", help="skip ray stop/start (reuse a running head)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running")
    args = parser.parse_args()

    base = Path(args.base)
    exp = EXPERIMENTS[args.experiment]
    model = Path(args.model)
    model_name = model.name
    paths = {
        "slime": base / "slime",
        "conda_env": base / "conda-envs" / "slime",
        "megatron": base / "Megatron-LM",
        "model": model,
        "ref_load": Path(args.ref_load) if args.ref_load else model.parent / f"{model_name}_torch_dist",
        "save": base / "ckpts" / f"{args.experiment}-{model_name}",
        "data": Path(args.data) if args.data else base / exp["data_suffix"],
    }
    required = {k: v for k, v in paths.items() if k != "save"}
    missing = [f"{name}: {path}" for name, path in required.items() if not path.exists()]
    if missing:
        raise SystemExit("缺少以下路径（请先完成环境构建/模型下载/数据准备）:\n  " + "\n  ".join(missing))

    # preset scaling
    preset = SMOKE if args.smoke else FULL
    rollout_batch = args.rollout_batch_size or preset["rollout_batch_size"]
    n_samples = args.n_samples_per_prompt or preset["n_samples_per_prompt"]
    args.rollout_batch_size = rollout_batch
    args.n_samples_per_prompt = n_samples
    args.num_rollout = args.num_rollout if args.num_rollout is not None else preset["num_rollout"]
    args.rollout_max_response_len = preset["rollout_max_response_len"]
    args.max_tokens_per_gpu = preset["max_tokens_per_gpu"]
    args.save_interval = preset["save_interval"] if args.save_interval is None else (args.save_interval or None)

    serper_key = args.serper_api_key or os.environ.get("SERPER_API_KEY")
    if not serper_key:
        # fall back to the repo's .env (KEY=VALUE lines)
        env_file = REPO_ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("SERPER_API_KEY="):
                    serper_key = line.split("=", 1)[1].strip() or None
    if not serper_key and args.experiment == "search-r1":
        raise SystemExit("search-r1 需要 serper.dev API key：写入 .env 的 SERPER_API_KEY，或传 --serper-api-key（https://serper.dev 申请）")

    model_script = (
        Path(args.model_script)
        if args.model_script
        else paths["slime"] / "scripts" / "models" / f"{model_name}.sh"
    )
    model_args = parse_model_args(model_script)
    train_args = build_train_args(args, paths, model_args)
    opd_type = exp.get("opd_type")

    if opd_type == "sglang":
        if not args.opd_teacher_model:
            raise SystemExit("opsd-v1 需要 --opd-teacher-model（同一基座的 Instruct 版 HF 路径，须同 tokenizer）")
        if not Path(args.opd_teacher_model).exists():
            raise SystemExit(f"教师模型不存在: {args.opd_teacher_model}")
        if args.num_gpus == 1:
            print("[train] 注意：单卡运行，教师服务器与训练/rollout 共用 GPU 0，"
                  "默认教师显存占比 0.12、学生 sglang 0.25")

    if args.env_kind == "conda":
        env_name = args.env_name or str(base / "conda-envs" / "slime")
        activate = f"source {shlex.quote(args.conda_init)} && conda activate {shlex.quote(env_name)}"
    else:
        if not args.env_name:
            raise SystemExit("--env-kind micromamba 需要 --env-name")
        micromamba = args.micromamba_bin or str(base / "micromamba" / "bin" / "micromamba")
        activate = f'eval "$({shlex.quote(micromamba)} shell hook -s bash)" && micromamba activate {args.env_name}'

    # ray rebuilds LD_LIBRARY_PATH for workers (dropping the conda env's lib
    # dirs), so the env's cuda_home/lib + lib must be re-injected explicitly.
    env_ld = ":".join([f"{paths['conda_env']}/cuda_home/lib", f"{paths['conda_env']}/lib", os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    env_vars = {
        "PYTHONPATH": ":".join(
            [str(paths["megatron"]), str(paths["slime"]), str(REPO_ROOT), str(REPO_ROOT / "src"), str(REPO_ROOT / "experiments")]
        ),
        "LD_LIBRARY_PATH": env_ld,
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "HF_HOME": str(base / "hf-cache"),
        # OPSD knobs (slime's parser drops unknown CLI flags, so they
        # travel as env vars; see experiments/opsd.py)
        "OPSD_TINKER_CLIP": str(args.opsd_tinker_clip),
        "OPSD_JSD_BETA": str(args.opsd_jsd_beta),
        "OPSD_JSD_TOKEN_CLIP": str(args.opsd_jsd_token_clip),
        "OPSD_LOSS_TEMPERATURE": str(args.opsd_loss_temperature),
        "OPSD_TASK_REWARD": "1" if args.opsd_task_reward else "0",
    }
    if serper_key:
        env_vars["SERPER_API_KEY"] = serper_key
    runtime_env = {"env_vars": env_vars}

    train_cmd = "python3 train.py " + " ".join(train_args)
    job_submit = (
        "ray job submit --address=http://127.0.0.1:8265 "
        f"--runtime-env-json={shlex.quote(json.dumps(runtime_env))} "
        f"--working-dir {shlex.quote(str(paths['slime']))} "
        f"-- {train_cmd}"
    )
    # --no-restart-ray：跳过 stop **和** start（复用已运行的 head，直接 submit；
    # 旧实现只跳 stop、start 仍无条件执行，与 help 语义不符且会二次拉起失败）
    ray_start = (
        "ray stop --force >/dev/null 2>&1; "
        f"ray start --head --node-ip-address 127.0.0.1 --num-gpus {args.num_gpus} "
        "--disable-usage-stats && "
    )
    full_cmd = f"{activate} && " + ("" if args.no_restart_ray else ray_start) + job_submit

    print(f"[train] mode={'smoke' if args.smoke else 'full'}, "
          f"rollout_batch={rollout_batch}×n={n_samples}, global={rollout_batch * n_samples}, "
          f"num_rollout={args.num_rollout}, gpus={args.num_gpus}")
    print(f"[train] {full_cmd}")
    if args.dry_run:
        return

    teacher_proc = None
    if opd_type == "sglang":
        teacher_proc = launch_teacher_server(args, paths, activate)
    try:
        result = subprocess.run(["bash", "-lc", full_cmd], cwd=str(paths["slime"]))
    finally:
        if teacher_proc is not None:
            _kill_process_group(teacher_proc)
            print("[train] teacher server stopped")
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
