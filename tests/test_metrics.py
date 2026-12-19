"""metrics：渲染格式、label 转义、确定性、reset、防御性校验。"""

import pytest

from search_harness.runtime import metrics
from search_harness.runtime.metrics import Registry, registry, reset_metrics


def test_counter_inc_and_render():
    reg = Registry()
    counter = reg.counter("test_counter_total", "计数器", ("label_a",))
    counter.inc(label_a="x")
    counter.inc(2, label_a="x")
    counter.inc(label_a="y")
    rendered = reg.render()
    assert "# HELP test_counter_total 计数器" in rendered
    assert "# TYPE test_counter_total counter" in rendered
    assert 'test_counter_total{label_a="x"} 3' in rendered
    assert 'test_counter_total{label_a="y"} 1' in rendered


def test_gauge_set():
    reg = Registry()
    gauge = reg.gauge("test_gauge", "g", ("state",))
    gauge.set(2, state="open")
    assert 'test_gauge{state="open"} 2' in reg.render()


def test_histogram_buckets_cumulative():
    reg = Registry()
    hist = reg.histogram("test_duration_seconds", "h", [0.5, 1.0])
    hist.observe(0.3)
    hist.observe(0.7)
    hist.observe(2.0)
    rendered = reg.render()
    assert 'test_duration_seconds_bucket{le="0.5"} 1' in rendered
    assert 'test_duration_seconds_bucket{le="1.0"} 2' in rendered
    assert 'test_duration_seconds_bucket{le="+Inf"} 3' in rendered
    assert "test_duration_seconds_sum 3" in rendered
    assert "test_duration_seconds_count 3" in rendered


def test_histogram_with_labels():
    reg = Registry()
    hist = reg.histogram("test_latency", "h", [1.0], ("path",))
    hist.observe(0.5, path="/search")
    rendered = reg.render()
    assert 'test_latency_bucket{path="/search",le="1.0"} 1' in rendered


def test_label_escaping():
    reg = Registry()
    counter = reg.counter("test_escaped", "e", ("v",))
    counter.inc(v='a"b\\c\nd')
    rendered = reg.render()
    assert r'test_escaped{v="a\"b\\c\nd"}' in rendered


def test_rendering_is_deterministic_and_sorted():
    reg = Registry()
    counter = reg.counter("zz_counter", "z", ("k",))
    counter.inc(k="b")
    counter.inc(k="a")
    other = reg.counter("aa_counter", "a", ("k",))
    other.inc(k="x")
    first = reg.render()
    assert first == reg.render()
    assert first.index("aa_counter") < first.index("zz_counter")
    assert first.index('k="a"') < first.index('k="b"')


def test_unused_metrics_not_rendered():
    reg = Registry()
    reg.counter("never_touched", "未使用")
    assert "never_touched" not in reg.render()


def test_duplicate_registration_returns_same_metric():
    reg = Registry()
    c1 = reg.counter("dup", "d")
    c2 = reg.counter("dup", "d")
    assert c1 is c2
    try:
        reg.gauge("dup", "d")
        raise AssertionError("类型冲突注册应报错")
    except ValueError:
        pass


def test_reset_clears_values():
    reg = Registry()
    counter = reg.counter("r", "r")
    counter.inc()
    reg.reset()
    assert "r" not in reg.render()


def test_default_registry_predefined_metrics():
    metrics.reset_metrics()
    metrics.provider_requests.inc(provider="p", outcome="ok")
    metrics.inflight_requests.inc()
    rendered = registry().render()
    assert "search_harness_provider_requests_total" in rendered
    assert "search_harness_inflight_requests 1" in rendered
    # 未使用的预定义指标不出现
    assert "trace_emit_total" not in rendered
    reset_metrics()


# ---- 防御性校验（review 修复回归）----


def test_observe_invalid_value_leaves_renderable_state():
    reg = Registry()
    hist = reg.histogram("h", "h", [1.0])
    with pytest.raises(TypeError):
        hist.observe(None)  # 不可比较：不留下半更新状态
    # render 不得因历史损坏而 KeyError
    rendered = reg.render()
    assert "h" not in rendered or "h_sum" in rendered
    # 后续合法 observe 正常工作
    hist.observe(0.5)
    assert 'h_bucket{le="1.0"} 1' in reg.render()


def test_observe_non_summable_value_raises_before_state_change():
    from decimal import Decimal

    reg = Registry()
    hist = reg.histogram("h", "h", [1.0])
    with pytest.raises(TypeError):
        hist.observe(Decimal("0.5"))
    assert "h" not in reg.render()


def test_labels_must_match_declaration():
    reg = Registry()
    counter = reg.counter("c", "c", ("a",))
    with pytest.raises(ValueError, match="标签不匹配"):
        counter.inc(b=1)
    with pytest.raises(ValueError, match="标签不匹配"):
        counter.inc()  # 缺声明的 a


def test_label_values_must_be_str():
    reg = Registry()
    counter = reg.counter("c", "c", ("v",))
    with pytest.raises(TypeError, match="str"):
        counter.inc(v=1)


def test_reserved_label_names_rejected():
    reg = Registry()
    with pytest.raises(ValueError):
        reg.counter("c", "c", ("__name__",))
    with pytest.raises(ValueError):
        reg.histogram("h", "h", [1.0], ("le",))
    # 写入侧：le 不是声明的 label，由标签不匹配拦截
    hist = reg.histogram("h2", "h2", [1.0], ("path",))
    with pytest.raises(ValueError):
        hist.observe(0.5, le="7")


def test_duplicate_buckets_rejected():
    reg = Registry()
    with pytest.raises(ValueError, match="重复"):
        reg.histogram("h", "h", [1.0, 1.0])


def test_invalid_metric_name_rejected():
    reg = Registry()
    with pytest.raises(ValueError, match="指标名"):
        reg.counter("foo-bar", "非法名字")


def test_help_escapes_newlines():
    reg = Registry()
    counter = reg.counter("c", "第一行\n第二行")
    counter.inc()
    rendered = reg.render()
    assert "# HELP c 第一行\\n第二行" in rendered
    assert "\n第二行" not in rendered


def test_reregister_with_conflicting_config_rejected():
    reg = Registry()
    reg.counter("c", "c", ("a",))
    with pytest.raises(ValueError):
        reg.counter("c", "c", ("b",))
    reg.histogram("h", "h", [1.0])
    with pytest.raises(ValueError):
        reg.histogram("h", "h", [2.0])


def test_counter_negative_increment_rejected():
    reg = Registry()
    counter = reg.counter("c", "c")
    with pytest.raises(ValueError, match="负增量"):
        counter.inc(-1)
