"""URL/SSRF 校验：格式拒绝表、私网 IP 全谱系、hostname 解析（注入 resolver，离线不依赖 DNS）。"""

import asyncio

import pytest

from search_harness.runtime.urls import URLValidationError, validate_public_url


def run(coro):
    return asyncio.run(coro)


def resolve_to(*addrs):
    async def resolver(host, port):
        return list(addrs)

    return resolver


# ---- 允许 ----


def test_public_https_allowed_with_injected_resolver():
    url = "https://example.com/path?q=1"
    assert run(validate_public_url(url, resolver=resolve_to("93.184.216.34"))) == url


def test_public_ip_literal_allowed_without_dns():
    assert (
        run(validate_public_url("http://93.184.216.34/doc"))
        == "http://93.184.216.34/doc"
    )


def test_allow_private_skips_network_validation():
    url = "https://internal.example.com/x"
    assert run(validate_public_url(url, allow_private=True)) == url
    assert run(validate_public_url("http://127.0.0.1/x", allow_private=True)) == "http://127.0.0.1/x"


# ---- 格式拒绝 ----


def test_scheme_whitelist():
    for url in ("file:///etc/passwd", "ftp://x.com", "gopher://x.com"):
        with pytest.raises(URLValidationError):
            run(validate_public_url(url))


def test_userinfo_rejected():
    with pytest.raises(URLValidationError, match="userinfo"):
        run(validate_public_url("https://user:pass@example.com"))


def test_control_characters_rejected():
    with pytest.raises(URLValidationError, match="控制字符"):
        run(validate_public_url("https://example.com/\x00x"))
    with pytest.raises(URLValidationError, match="控制字符"):
        run(validate_public_url("https://example.com/\x7f"))


def test_empty_host_rejected():
    for url in ("https:///path", "not-a-url", "https://"):
        with pytest.raises(URLValidationError):
            run(validate_public_url(url))


def test_invalid_port_rejected():
    with pytest.raises(URLValidationError, match="端口"):
        run(validate_public_url("https://example.com:99999"))


def test_unbracketed_ipv6_rejected():
    # 未加方括号的 IPv6 会被 urlsplit 截断解析（最后一段被当端口）：
    # 显式拒绝，不静默放行错误格式
    with pytest.raises(URLValidationError, match="方括号"):
        run(validate_public_url("http://fc00::1/x"))


def test_overlong_url_rejected():
    with pytest.raises(URLValidationError, match="超长"):
        run(validate_public_url("https://example.com/" + "a" * 5000))


def test_non_string_rejected():
    with pytest.raises(URLValidationError):
        run(validate_public_url(123))


# ---- IP 字面量拒绝表 ----


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "172.31.255.255",
        "192.168.1.1",
        "169.254.169.254",  # 云元数据
        "0.0.0.0",
        "[::1]",
        "[fc00::1]",  # ULA
        "[fe80::1]",  # link-local
        "[::ffff:10.0.0.1]",  # IPv4-mapped 私网
        "[::ffff:127.0.0.1]",
    ],
)
def test_private_ip_literals_rejected(host):
    with pytest.raises(URLValidationError):
        run(validate_public_url(f"http://{host}/x"))


# ---- hostname 解析 ----


def test_hostname_resolving_to_private_rejected():
    with pytest.raises(URLValidationError, match="非公网"):
        run(
            validate_public_url(
                "https://evil.example.com", resolver=resolve_to("10.0.0.5")
            )
        )


def test_hostname_any_private_address_rejected():
    # 多地址解析：只要有一个是私网就拒绝（防 DNS 轮询绕过）
    with pytest.raises(URLValidationError):
        run(
            validate_public_url(
                "https://evil.example.com",
                resolver=resolve_to("93.184.216.34", "192.168.1.10"),
            )
        )


def test_hostname_resolution_failure_rejected():
    with pytest.raises(URLValidationError, match="无结果"):
        run(validate_public_url("https://no-such.example.com", resolver=resolve_to()))


def test_hostname_invalid_resolved_address_rejected():
    with pytest.raises(URLValidationError, match="非法地址"):
        run(
            validate_public_url(
                "https://bad.example.com", resolver=resolve_to("not-an-ip")
            )
        )


def test_metadata_ipv6_variants_rejected():
    # IPv4-mapped 元数据地址也必须拒绝（走 _is_public_ip 的 ipv4_mapped 分支）
    with pytest.raises(URLValidationError, match="非公网"):
        run(validate_public_url("http://[::ffff:169.254.169.254]/x"))


@pytest.mark.parametrize(
    "host",
    [
        "[::127.0.0.1]",  # IPv4-compatible loopback
        "[64:ff9b::a9fe:a9fe]",  # NAT64 编码 169.254.169.254
        "[2002:7f00:1::]",  # 6to4 编码 127.0.0.1
    ],
)
def test_ipv6_transition_encodings_rejected(host):
    with pytest.raises(URLValidationError):
        run(validate_public_url(f"http://{host}/x"))


def test_hostname_dns_failure_wrapped_as_validation_error():
    # 真实解析失败（NXDOMAIN 等）必须以 URLValidationError 上抛（fail-closed）
    with pytest.raises(URLValidationError, match="DNS 解析失败"):
        run(validate_public_url("http://no-such-host.invalid/"))
