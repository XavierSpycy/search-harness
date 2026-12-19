"""最小 Prometheus 文本格式指标库（纯标准库，零依赖）。

手写 Counter/Gauge/Histogram：线程安全、label 确定性排序渲染、
``render_metrics()`` 输出 ``text/plain; version=0.0.4``。

约定：
- label 值绝不包含 URL/请求路径（防高基数与凭证泄漏），熔断/重试层
  的 provider 只含模型名或引擎类名；
- 从未被 observe/inc/set 过的指标不出现在渲染输出里（Prometheus 惯例）；
- 渲染输出按 (metric_name, label 元组) 排序，输出确定性；
- 写入防御：label 集合必须与声明一致、值必须为 str、``le``/``__name__``
  是保留 label 名、counter 不接受负增量、observe 先校验后写状态
  （可抛错的比较/求和绝不留下半更新状态）。
"""
import re
import threading
from typing import Dict, List, Tuple

LabelSet = Tuple[Tuple[str, str], ...]

PROVIDER_BUCKETS = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120]
HTTP_BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10]
STREAM_BUCKETS = [0.05, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300]
TRACE_BYTES_BUCKETS = [1000, 10000, 100000, 1000000, 4000000, 8000000, 16000000]

_METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
# __name__ 可劫持指标名；le 是 histogram 的桶 label，冲突会产生重复序列
_RESERVED_LABEL_NAMES = {"__name__", "le"}


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _escape_help(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n")


def _format_value(value: float) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _validate_labelnames(labelnames: Tuple[str, ...]) -> None:
    for name in labelnames:
        if not _LABEL_NAME_RE.match(name) or name in _RESERVED_LABEL_NAMES:
            raise ValueError(f"非法 label 名：{name!r}（保留名或不符合 [a-zA-Z_][a-zA-Z0-9_]*）")


class _Metric:
    def __init__(
        self,
        name: str,
        help_text: str,
        metric_type: str,
        labelnames: Tuple[str, ...],
    ):
        if not _METRIC_NAME_RE.match(name):
            raise ValueError(f"非法指标名：{name!r}（须匹配 [a-zA-Z_:][a-zA-Z0-9_:]*）")
        _validate_labelnames(labelnames)
        self.name = name
        self.help = help_text
        self.metric_type = metric_type
        self.labelnames = labelnames
        self._lock = threading.Lock()
        self._values: Dict[LabelSet, float] = {}

    def _key(self, labels: Dict[str, str]) -> LabelSet:
        if set(labels) != set(self.labelnames):
            raise ValueError(
                f"标签不匹配：声明 {sorted(self.labelnames)}，收到 {sorted(labels)}"
            )
        for key, value in labels.items():
            if not isinstance(value, str):
                raise TypeError(f"label 值必须是 str：{key}={value!r}")
        return tuple(sorted(labels.items()))


class Counter(_Metric):
    def __init__(self, name: str, help_text: str, labelnames: Tuple[str, ...] = ()):
        super().__init__(name, help_text, "counter", labelnames)

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        if amount < 0:
            raise ValueError("counter 不允许负增量（破坏单调性）")
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def _render_sample(self, key: LabelSet) -> str:
        value = self._values[key]
        if not key:
            return f"{self.name} {_format_value(value)}"
        labels = ",".join(f'{k}="{_escape_label(v)}"' for k, v in key)
        return f"{self.name}{{{labels}}} {_format_value(value)}"


class Gauge(_Metric):
    def __init__(self, name: str, help_text: str, labelnames: Tuple[str, ...] = ()):
        super().__init__(name, help_text, "gauge", labelnames)

    def set(self, value: float, **labels: str) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = value

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def _render_sample(self, key: LabelSet) -> str:
        value = self._values[key]
        if not key:
            return f"{self.name} {_format_value(value)}"
        labels = ",".join(f'{k}="{_escape_label(v)}"' for k, v in key)
        return f"{self.name}{{{labels}}} {_format_value(value)}"


class Histogram(_Metric):
    def __init__(
        self,
        name: str,
        help_text: str,
        buckets: List[float],
        labelnames: Tuple[str, ...] = (),
    ):
        super().__init__(name, help_text, "histogram", labelnames)
        if len(set(buckets)) != len(buckets):
            raise ValueError(f"重复 bucket 值：{sorted(buckets)}")
        self.buckets = sorted(buckets)
        self._counts: Dict[LabelSet, List[float]] = {}
        self._sums: Dict[LabelSet, float] = {}

    def observe(self, value: float, **labels: str) -> None:
        key = self._key(labels)
        # 先做全部可抛错的计算，再改状态：损坏的输入绝不留下半更新状态
        # （_counts 已建而 _sums 缺失会让 render 永久 KeyError）
        try:
            bound_index = next(
                (i for i, bound in enumerate(self.buckets) if value <= bound),
                None,
            )
            new_sum = self._sums.get(key, 0.0) + value
        except TypeError:
            raise TypeError(f"observe 值不可比较/不可求和：{value!r}") from None
        with self._lock:
            # 末尾额外一桶是 +Inf：超界的观察值也必须被 count 统计
            counts = self._counts.setdefault(key, [0.0] * (len(self.buckets) + 1))
            if bound_index is None:
                counts[-1] += 1.0
            else:
                # 只落最小匹配桶；渲染时按累计值输出（Prometheus 语义）
                counts[bound_index] += 1.0
            self._sums[key] = new_sum

    def _render_samples(self, key: LabelSet) -> List[str]:
        counts = self._counts[key]
        total = self._sums.get(key, 0.0)
        labels_str = ",".join(f'{k}="{_escape_label(v)}"' for k, v in key)
        label_part = labels_str + "," if labels_str else ""
        # 无 label 的 sum/count 不带 {}（Prometheus 文本惯例）
        tail = f"{{{labels_str}}}" if labels_str else ""
        lines = []
        cumulative = 0.0
        for i, bound in enumerate(self.buckets):
            cumulative += counts[i]
            lines.append(
                f"{self.name}_bucket{{{label_part}le=\"{bound}\"}} {_format_value(cumulative)}"
            )
        cumulative += counts[-1]
        lines.append(
            f"{self.name}_bucket{{{label_part}le=\"+Inf\"}} {_format_value(cumulative)}"
        )
        lines.append(f"{self.name}_sum{tail} {_format_value(total)}")
        lines.append(f"{self.name}_count{tail} {_format_value(cumulative)}")
        return lines


class Registry:
    """进程级指标注册表。同名同配置返回同一实例；配置冲突显式报错。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._metrics: Dict[str, _Metric] = {}

    def counter(self, name: str, help_text: str, labelnames: Tuple[str, ...] = ()) -> Counter:
        return self._get_or_create(name, help_text, "counter", labelnames)

    def gauge(self, name: str, help_text: str, labelnames: Tuple[str, ...] = ()) -> Gauge:
        return self._get_or_create(name, help_text, "gauge", labelnames)

    def histogram(
        self,
        name: str,
        help_text: str,
        buckets: List[float],
        labelnames: Tuple[str, ...] = (),
    ) -> Histogram:
        with self._lock:
            existing = self._metrics.get(name)
            if existing is not None:
                if not isinstance(existing, Histogram):
                    raise ValueError(f"指标 {name} 已注册为 {existing.metric_type}")
                if list(existing.buckets) != sorted(buckets) or existing.labelnames != labelnames:
                    raise ValueError(f"指标 {name} 重注册配置冲突（buckets/labelnames 不一致）")
                return existing
            metric = Histogram(name, help_text, buckets, labelnames)
            self._metrics[name] = metric
            return metric

    def _get_or_create(
        self, name: str, help_text: str, metric_type: str, labelnames: Tuple[str, ...]
    ) -> _Metric:
        with self._lock:
            existing = self._metrics.get(name)
            if existing is not None:
                if existing.metric_type != metric_type:
                    raise ValueError(
                        f"指标 {name} 已注册为 {existing.metric_type}，不能以 {metric_type} 重复注册"
                    )
                if existing.labelnames != labelnames:
                    raise ValueError(f"指标 {name} 重注册 labelnames 冲突")
                return existing
            cls = {"counter": Counter, "gauge": Gauge}[metric_type]
            metric = cls(name, help_text, labelnames)
            self._metrics[name] = metric
            return metric

    def render(self) -> str:
        # 先拷贝注册表快照再逐个取指标锁：锁获取顺序固定为
        # registry._lock → metric._lock，无反向路径，不会死锁
        with self._lock:
            metrics = sorted(self._metrics.items())
        lines: List[str] = []
        for _, metric in metrics:
            with metric._lock:
                if not metric._values and not getattr(metric, "_counts", None):
                    continue
                lines.append(f"# HELP {metric.name} {_escape_help(metric.help)}")
                lines.append(f"# TYPE {metric.name} {metric.metric_type}")
                if isinstance(metric, Histogram):
                    for key in sorted(metric._counts):
                        lines.extend(metric._render_samples(key))
                else:
                    for key in sorted(metric._values):
                        lines.append(metric._render_sample(key))
        return "\n".join(lines) + ("\n" if lines else "")

    def reset(self) -> None:
        with self._lock:
            for metric in self._metrics.values():
                with metric._lock:
                    metric._values.clear()
                    if isinstance(metric, Histogram):
                        metric._counts.clear()
                        metric._sums.clear()


_default_registry = Registry()


def registry() -> Registry:
    return _default_registry


def reset_metrics() -> None:
    """清空全部指标值（测试隔离用）。"""
    _default_registry.reset()


# ---- 预定义指标（按模块初始化，未使用的指标不出现在输出里）----

provider_requests = _default_registry.counter(
    "search_harness_provider_requests_total",
    "Provider 逻辑请求计数（成功/错误/熔断打开）",
    ("provider", "outcome"),
)
provider_retries = _default_registry.counter(
    "search_harness_provider_retries_total",
    "Provider 重试尝试总次数",
    ("provider",),
)
provider_duration = _default_registry.histogram(
    "search_harness_provider_duration_seconds",
    "Provider 逻辑请求墙钟耗时（含重试）",
    PROVIDER_BUCKETS,
    ("provider",),
)
circuit_breaker_state = _default_registry.gauge(
    "search_harness_circuit_breaker_state",
    "熔断器状态：0 closed / 1 half_open / 2 open",
    ("provider",),
)
circuit_breaker_trips = _default_registry.counter(
    "search_harness_circuit_breaker_trips_total",
    "熔断器打开次数",
    ("provider",),
)

http_requests = _default_registry.counter(
    "search_harness_http_requests_total",
    "HTTP 请求计数",
    ("path", "status"),
)
http_request_duration = _default_registry.histogram(
    "search_harness_http_request_duration_seconds",
    # 中间件视角是到响应头（TTFB）；/search 的完整流时长见 search_stream_duration
    "HTTP 请求到首字节耗时",
    HTTP_BUCKETS,
    ("path",),
)
search_stream_duration = _default_registry.histogram(
    "search_harness_search_stream_duration_seconds",
    "/search SSE 流总耗时",
    STREAM_BUCKETS,
    ("outcome",),
)
inflight_requests = _default_registry.gauge(
    "search_harness_inflight_requests",
    "当前 in-flight /search 请求数",
)
trace_emit = _default_registry.counter(
    "search_harness_trace_emit_total",
    "trace 发射结果计数",
    ("outcome",),
)
trace_emit_bytes = _default_registry.histogram(
    "search_harness_trace_emit_bytes",
    "trace 发射字节数",
    TRACE_BYTES_BUCKETS,
)
