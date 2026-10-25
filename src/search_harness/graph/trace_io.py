"""Trace 序列化与输出。

服务侧：trace 以结构化日志（stdout 一行纯 JSON）发射，磁盘/收集由
日志系统负责；离线 shadow 对比与 replay 从重定向的服务日志或日志
平台里用 tolerant 模式解析回 trajectory。

离线脚本侧：JsonlTraceWriter 作为落盘工具仍可用，记录 schema 与
日志行完全一致。写方不依赖任何训练概念，格式通过 schema_version 演进。

每条 trace 记录带 `"event": "trace"` 判别字段：混合日志中只有 trace
行会被解析为 trajectory，外来 JSON 行（即使含 schema_version）当噪音
跳过；schema 版本不匹配则抛 TraceSchemaError 显式报错，避免离线任务
在空数据集上静默运行。

payload 中可能包含 dataclass 对象（SearchResult / PageContent /
Message / ToolCall），序列化时打 `_type` 标签，反序列化按注册表还原；
未注册的标签保留原 dict（不丢数据、不崩溃），因为 replay 时节点代码
需要真正的对象。

格式迁移政策（schema evolution）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
- **v1 内只做加字段（additive）**：新字段读侧一律走 .get + 缺省值，
  旧行天然兼容；旧读者忽略未知字段，新读者读旧行用缺省。
- **破坏性变更（删字段/改语义）必须升 schema_version**：旧读者遇到
  新行抛 TraceSchemaError（tolerant 模式同样抛出，绝不静默跳过）；
  这是唯一的版本检测机制，不允许"尽力解析"。
- **v2 读者保持对 v1 行的读取能力**（from_dict 按版本分支 + 缺省），
  迁移可灰度：先升级读者，再升级写者。
- **reward 不落 trace**：打分默认重算，轨迹保持纯数据可重放；昂贵
  打分器（PRM/LLM-judge）用 ``rl.RewardCache`` 侧缓存（按 trace_id +
  打分器名键控的独立 side file），不进 trace schema。
- **行契约**：trace 行永远是单行纯 JSON、必含 event=="trace"；任何
  字段的添加都不得破坏这一识别方式。
"""
import asyncio
import json
import logging
import math
import os
import sys
import threading
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Type

from search_harness.engines.schemas import PageContent, SearchResult
from search_harness.graph.trace import StepRecord, Trajectory
from search_harness.llm.schemas import Message, ToolCall

# 专用 logger：运维/采集器可按名过滤分流；输出为纯 JSON 行（无日志前缀）
trace_logger = logging.getLogger("search_harness.trace")
_logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
EVENT_FIELD = "event"
TRACE_EVENT = "trace"

_TYPE_TAG = "_type"

# 已知可还原的 dataclass 类型注册表；未注册类型保留为 dict 不丢数据
_REGISTRY: Dict[str, Type] = {}


class TraceSchemaError(ValueError):
    """trace 行 schema 版本不兼容：tolerant 读取不当作噪音静默跳过。"""


def register_type(cls: Type) -> Type:
    _REGISTRY[f"{cls.__module__}.{cls.__qualname__}"] = cls
    return cls


register_type(SearchResult)
register_type(PageContent)
register_type(Message)
register_type(ToolCall)


def _encode(value: Any) -> Any:
    if is_dataclass(value):
        return {
            _TYPE_TAG: f"{type(value).__module__}.{type(value).__qualname__}",
            **{f.name: _encode(getattr(value, f.name)) for f in fields(value)},
        }
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        # NaN/inf 不是合法 JSON：编码为字符串，严格解析的采集器可正常接收
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        tag = value.get(_TYPE_TAG)
        if tag is not None and not isinstance(tag, str):
            # 非字符串 _type 值（dict/list）：普通数据，不当作类型标签
            tag = None
        if tag is not None:
            cls = _REGISTRY.get(tag)
            if cls is not None:
                try:
                    return cls(
                        **{k: _decode(v) for k, v in value.items() if k != _TYPE_TAG}
                    )
                except TypeError:
                    # 与注册类型撞名的普通数据：按普通 dict 处理，不丢数据不崩溃
                    pass
            # 未注册（或重建失败）：保留原样（含 _type 键），不静默剥键
            return {key: _decode(item) for key, item in value.items()}
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def trajectory_to_dict(trajectory: Trajectory) -> Dict[str, Any]:
    # final_payload 与最后一步快照相同时省略整个 key（而非写 null）：
    # trace 体积减半，且读回时能与"显式 null"区分开
    final_payload = trajectory.final_payload
    dedup_final = (
        final_payload is not None
        and bool(trajectory.steps)
        and (
            final_payload is trajectory.steps[-1].payload
            or final_payload == trajectory.steps[-1].payload
        )
    )
    data = {
        EVENT_FIELD: TRACE_EVENT,
        "schema_version": SCHEMA_VERSION,
        "meta": _encode(trajectory.meta),
        "initial_payload": _encode(trajectory.initial_payload),
        "steps": [
            {
                "node": step.node,
                "payload": _encode(step.payload),
                "latency_ms": step.latency_ms,
                # 旧行缺省 None：训练折叠对旧轨迹无归因，需报告而非猜测
                "call_range": list(step.call_range) if step.call_range else None,
            }
            for step in trajectory.steps
        ],
        "final_payload": _encode(None if dedup_final else final_payload),
        "terminated": trajectory.terminated,
        "truncated": trajectory.truncated,
        "llm_calls": _encode(trajectory.llm_calls),
    }
    if dedup_final:
        del data["final_payload"]
    return data


def trajectory_from_dict(data: Dict[str, Any]) -> Trajectory:
    if data.get(EVENT_FIELD) != TRACE_EVENT:
        raise ValueError(f"非 trace 记录（缺少 event={TRACE_EVENT} 判别字段）")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise TraceSchemaError(
            f"不支持的 trace schema 版本：{data.get('schema_version')}（当前 {SCHEMA_VERSION}）"
        )
    # 显式 JSON null 一律兜底为默认值（与缺省同义），避免对 None 迭代抛 TypeError
    llm_calls = _decode(data.get("llm_calls") or [])
    for call in llm_calls:
        if not (isinstance(call, (list, tuple)) and len(call) == 2):
            raise ValueError(f"llm_calls 元素必须是 (请求, 响应) 二元组，收到：{call!r}")
    steps = [
        StepRecord(
            node=step["node"],
            payload=_decode(step["payload"]),
            latency_ms=step["latency_ms"],
            call_range=tuple(step["call_range"]) if step.get("call_range") else None,
        )
        for step in data.get("steps") or []
    ]
    if "final_payload" in data:
        final_payload = _decode(data["final_payload"])
    elif steps:
        # to_dict 去重时省略了整个 key：与最后一步快照一致
        final_payload = steps[-1].payload
    else:
        final_payload = None
    return Trajectory(
        steps=steps,
        final_payload=final_payload,
        terminated=data.get("terminated", False),
        truncated=data.get("truncated", False),
        llm_calls=[tuple(call) for call in llm_calls],
        initial_payload=_decode(data.get("initial_payload")),
        meta=_decode(data.get("meta") or {}),
    )


# configure_trace_logging 自己安装的 handler 标记：用于识别并重绑过期的 stdout
_STDOUT_HANDLER_MARKER = "_trace_json_stdout_handler"


def configure_trace_logging() -> None:
    """配置 trace logger，保证 stdout 上始终是纯 JSON 行。

    - propagate 恒设 False（避免根 handler 重复输出/带前缀）；
    - level 仅在未显式设置（NOTSET）时设为 INFO——外部显式设置的
      级别视为有意配置，予以尊重；
    - 本模块的 stdout handler 打标记，stdout 被替换/关闭后自动重绑；
    - 外部接管者（运维自定义 handler）不受影响。
    """
    if trace_logger.level == logging.NOTSET:
        trace_logger.setLevel(logging.INFO)
    trace_logger.propagate = False

    ours = [h for h in trace_logger.handlers if getattr(h, _STDOUT_HANDLER_MARKER, False)]
    for handler in ours:
        if handler.stream is not sys.stdout:
            # stdout 已被替换（redirect/capture/嵌入场景）：移除过期绑定
            trace_logger.removeHandler(handler)
    if not any(h.stream is sys.stdout for h in ours):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        setattr(handler, _STDOUT_HANDLER_MARKER, True)
        trace_logger.addHandler(handler)


def log_trajectory(trajectory: Trajectory) -> None:
    """以结构化日志输出一条 trace（一行 JSON，schema 与落盘格式一致）。

    同步序列化，服务端在 asyncio.to_thread 中调用以免阻塞事件循环。
    """
    _emit_data(trajectory_to_dict(trajectory))


def _emit_data(data: Dict[str, Any], line: Optional[str] = None) -> int:
    """发射一行 trace JSON；返回发射字节数（UTF-8）。

    line 可选：调用方已序列化过（字节数预检）时复用，避免 8MB 级
    数据的重复 dumps/encode。
    """
    if line is None:
        line = json.dumps(data, ensure_ascii=False)
    trace_logger.info(line)
    return len(line.encode("utf-8"))


# ---- 服务侧发射大小上限 ----

DEFAULT_MAX_TRACE_BYTES = 8_000_000
_MIN_TRACE_BYTES = 1024

_TRUNCATION_META_KEYS = ("trace_id", "graph_hash", "emit_truncated", "emit_original_bytes")


@dataclass
class TraceEmitResult:
    """发射结果：ok 成功、truncated 是否截断、字节数统计。"""

    ok: bool
    truncated: bool
    original_bytes: int
    emitted_bytes: int


def log_trajectory_bounded_safely(
    trajectory: Trajectory, max_bytes: Optional[int] = None
) -> TraceEmitResult:
    """带大小上限的安全发射：超限按三级截断，原 trajectory 绝不修改。

    - max_bytes=None：默认 8MB；``<= 0`` 关闭上限（与 log_trajectory 等价）；
    - 一级：删 llm_calls；二级：steps payload 替换为 ``{"_truncated": true}``、
      清 initial/final_payload（保留 node/latency_ms/call_range 与步数）；
      三级：meta 只保留 trace_id/graph_hash 与截断标记；
    - 每一级都重测字节数，兜底输出最小合法 v1 envelope；
    - 截断行可被 read_trajectories 正常解析，但 replay 前必须检查
      ``meta["emit_truncated"]``（payload 已不可用）。

    训练侧（slime 胶水）不用此函数：折叠需要完整 steps，训练 trace
    不截断。
    """
    if max_bytes is None:
        max_bytes = DEFAULT_MAX_TRACE_BYTES
    if max_bytes <= 0:
        return _emit_plain_safely(trajectory)
    cap = max(max_bytes, _MIN_TRACE_BYTES)
    try:
        data = trajectory_to_dict(trajectory)
        # 不可序列化对象在 json.dumps 才暴露（_encode 对未知类型原样保留）
        line = json.dumps(data, ensure_ascii=False)
        original = len(line.encode("utf-8"))
    except Exception:
        _logger.warning("trace 序列化失败（不影响主流程）", exc_info=True)
        return TraceEmitResult(ok=False, truncated=False, original_bytes=0, emitted_bytes=0)

    if original <= cap:
        # 复用已序列化的行：不做二次 dumps
        emitted = _emit_data(data, line=line)
        return TraceEmitResult(ok=True, truncated=False, original_bytes=original, emitted_bytes=emitted)

    # 一级截断：清空 llm_calls（保留键，读侧缺省语义一致）+ 打标记
    # （复制数据，不动原 trajectory）
    truncated = dict(data)
    truncated["llm_calls"] = []
    meta = truncated.setdefault("meta", {})
    if not isinstance(meta, dict):
        meta = truncated["meta"] = {}
    meta["emit_truncated"] = True
    meta["emit_original_bytes"] = original
    if _fits(truncated, cap):
        return _emit_result(truncated, original, truncated_flag=True)

    # 二级截断：steps payload 全打标记，清 payload 快照
    for step in truncated.get("steps", []):
        step["payload"] = {"_truncated": True}
    truncated.pop("initial_payload", None)
    truncated.pop("final_payload", None)
    if _fits(truncated, cap):
        return _emit_result(truncated, original, truncated_flag=True)

    # 三级截断：meta 只保留标识字段 + 步序摘要，steps 清空——
    # 步数多时 steps 行本身就可能超限，只有清空才能保证 <= cap
    steps = truncated.get("steps", [])
    meta["emit_step_count"] = len(steps)
    meta["emit_step_nodes"] = [step["node"] for step in steps]
    truncated["steps"] = []
    truncated["meta"] = {
        key: meta[key]
        for key in ("trace_id", "graph_hash", "emit_truncated", "emit_original_bytes", "emit_step_count", "emit_step_nodes")
        if key in meta
    }
    return _emit_result(truncated, original, truncated_flag=True)


def _fits(data: Dict[str, Any], cap: int) -> bool:
    return len(json.dumps(data, ensure_ascii=False).encode("utf-8")) <= cap


def _emit_result(data: Dict[str, Any], original: int, truncated_flag: bool) -> TraceEmitResult:
    emitted = _emit_data(data)
    return TraceEmitResult(
        ok=True, truncated=truncated_flag, original_bytes=original, emitted_bytes=emitted
    )


def _emit_plain_safely(trajectory: Trajectory) -> TraceEmitResult:
    try:
        emitted = _emit_data(trajectory_to_dict(trajectory))
    except Exception:
        _logger.warning("trace 发射失败（不影响主流程）", exc_info=True)
        return TraceEmitResult(ok=False, truncated=False, original_bytes=0, emitted_bytes=0)
    return TraceEmitResult(
        ok=True, truncated=False, original_bytes=emitted, emitted_bytes=emitted
    )


def log_trajectory_safely(trajectory: Trajectory) -> bool:
    """带防护的 trace 发射：失败只告警、返回 False，绝不上抛。

    旁路产物的原则：trace 发射失败不能拖垮主路径（服务响应/训练
    rollout）。系统性失败通过重复告警在日志中显形。
    """
    try:
        log_trajectory(trajectory)
        return True
    except Exception:
        logging.getLogger(__name__).warning(
            "trace 发射失败（不影响主流程）", exc_info=True
        )
        return False


# ---- 训练侧落盘 sink ----

# 字符串注解：JsonlTraceWriter 类定义在本模块后面
_training_writer: Optional["JsonlTraceWriter"] = None
_training_writer_initialized = False


def _get_training_writer() -> Optional["JsonlTraceWriter"]:
    """训练侧 trace 落盘 writer（每进程单例，惰性初始化）。

    ``TRACE_OUTPUT_DIR`` 设置时启用：每进程一个文件
    （``traces_pid{pid}.jsonl``）——ray worker 是独立进程，跨进程写
    同一文件会交错损坏；未设置返回 None（退回 logger，进 ray 日志）。
    """
    global _training_writer, _training_writer_initialized
    if not _training_writer_initialized:
        _training_writer_initialized = True
        out_dir = os.environ.get("TRACE_OUTPUT_DIR")
        if out_dir:
            _training_writer = JsonlTraceWriter(
                out_dir, filename=f"traces_pid{os.getpid()}.jsonl"
            )
    return _training_writer


async def emit_training_trace(trajectory: Trajectory) -> bool:
    """训练侧 trace 发射（100% 全量，不采样——训练 trace 是分析资产）。

    - ``TRACE_OUTPUT_DIR`` 设置：落盘独立 JSONL（每进程一个文件），
      ray 日志保持可检索、文件独立打包/清理；
    - 未设置：退回 logger 发射（现状，随 ray 日志收集）。

    带防护：失败只告警、返回 False，绝不影响训练 rollout。
    """
    try:
        writer = _get_training_writer()
        if writer is not None:
            await writer.write(trajectory)
        else:
            log_trajectory_safely(trajectory)
        return True
    except Exception:
        _logger.warning("训练 trace 发射失败（不影响训练）", exc_info=True)
        return False


def _extract_json_span(line: str) -> Any:
    """tolerant 模式辅助：从带前缀的日志行中提取 JSON 片段。"""
    start, end = line.find("{"), line.rfind("}")
    if start < 0 or end <= start:
        return None
    return json.loads(line[start : end + 1])


class JsonlTraceWriter:
    """将 trajectory 以 JSONL 追加写入文件（一行一条）。

    供离线脚本/实验使用；在线服务走 log_trajectory，不负责落盘。
    序列化与磁盘写入在线程中执行，避免阻塞事件循环。
    """

    def __init__(self, trace_dir: str, filename: str = "traces.jsonl"):
        self._path = Path(trace_dir) / filename
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._file = None

    @property
    def path(self) -> Path:
        return self._path

    def _append(self, trajectory: Trajectory) -> None:
        # 序列化 + 磁盘写入全部在线程中执行，避免阻塞事件循环
        line = json.dumps(trajectory_to_dict(trajectory), ensure_ascii=False)
        with self._lock:
            if self._file is None:
                self._file = open(self._path, "a", encoding="utf-8")
            self._file.write(line + "\n")
            self._file.flush()

    async def write(self, trajectory: Trajectory) -> Path:
        await asyncio.to_thread(self._append, trajectory)
        return self._path

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def read_trajectories(path: str, strict: bool = True) -> Iterator[Trajectory]:
    """按行读回 trajectory（惰性迭代）。

    strict=True：纯 trace 文件，遇到非法行直接报错；
    strict=False：容忍混合服务日志（访问日志噪音行、带前缀的行、
    非 UTF-8 字节），只产出 trace 行；但 schema 版本不匹配的 trace
    行抛 TraceSchemaError 显式报错，绝不静默跳过。
    """
    errors = "strict" if strict else "replace"
    with open(path, encoding="utf-8", errors=errors) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield trajectory_from_dict(json.loads(line))
            except TraceSchemaError:
                raise
            except json.JSONDecodeError:
                if strict:
                    raise
                try:
                    span = _extract_json_span(line)
                except (json.JSONDecodeError, ValueError):
                    # 花括号噪音行提取失败：当噪音跳过，不让异常逃出 tolerant 处理
                    span = None
                if span is None:
                    continue
                try:
                    yield trajectory_from_dict(span)
                except TraceSchemaError:
                    raise
                except (ValueError, TypeError, AttributeError, KeyError):
                    continue
            except (ValueError, TypeError, AttributeError, KeyError):
                if strict:
                    raise
