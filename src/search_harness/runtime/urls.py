"""URL/SSRF 校验：抓取入口的不可信 URL 防护。

规则：
- scheme 仅 http/https；拒绝 userinfo（``user:pass@``）、控制字符、
  空 host、非法端口、超长（4096）；
- host 是 IP 字面量时直接判定；否则 DNS 解析，**任一**地址非公网
  （loopback/private/link-local/169.254.169.254 元数据/ULA/multicast/
  unspecified/IPv4-mapped 私网）即拒绝；解析失败同样拒绝（fail-closed）；
- ``allow_private=True`` 显式跳过网络校验（内网部署/离线评测逃生阀）；
- ``resolver`` 可注入（测试不依赖真实 DNS）。

best-effort 说明：DNS rebinding 的 TOCTOU 无法在第三方 crawler
（Jina/Firecrawl 自己抓取）场景彻底消除——本校验拦截的是"把私网
地址交给下游"这一层，不是完整安全边界。
"""
import asyncio
import ipaddress
import socket
import urllib.parse
from typing import Awaitable, Callable, Optional

MAX_URL_LENGTH = 4096
ALLOWED_SCHEMES = ("http", "https")

Resolver = Callable[[str, int], Awaitable[list]]


class URLValidationError(ValueError):
    """URL 未通过抓取安全校验（SSRF 防护拒绝或格式非法）。"""


def _is_public_ip(ip):
    # IPv4-mapped IPv6（::ffff:10.0.0.1）在各 Python 版本的 is_global
    # 行为不一致：显式提取映射的 IPv4 再判定
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if not ip.is_global:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        # 过渡技术编码的 IPv4 可绕过 is_global：
        # ::/96 IPv4-compatible、64:ff9b::/96 NAT64、2002::/16 6to4
        if ip in ipaddress.IPv6Network("::/96"):
            return False
        if ip in ipaddress.IPv6Network("64:ff9b::/96"):
            return False
        if ip in ipaddress.IPv6Network("2002::/16"):
            return False
    return True


def _resolve_host(host: str, port: int) -> set:
    loop = asyncio.get_running_loop()
    return loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)


async def validate_public_url(
    url: str,
    *,
    allow_private: bool = False,
    resolver: Optional[Resolver] = None,
) -> str:
    """校验 URL 可安全用于抓取；通过则原样返回，否则抛 URLValidationError。"""
    if not isinstance(url, str):
        raise URLValidationError(f"URL 必须是字符串：{type(url).__name__}")
    if len(url) > MAX_URL_LENGTH:
        raise URLValidationError(f"URL 超长（>{MAX_URL_LENGTH} 字符）")
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in url):
        raise URLValidationError("URL 含控制字符")
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError as exc:
        raise URLValidationError(f"URL 解析失败：{exc}") from None
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise URLValidationError(f"仅允许 http/https scheme：{parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise URLValidationError("URL 不允许包含 userinfo（user:pass@）")
    # 未加方括号的 IPv6 字面量（fc00::1）会被 urlsplit 截断解析
    # （最后一段被当端口）：显式拒绝，不静默放行错误格式
    if parsed.netloc.count(":") > 1 and not parsed.netloc.startswith("["):
        raise URLValidationError("IPv6 字面量必须加方括号：[...]")
    host = parsed.hostname
    if not host:
        raise URLValidationError("URL 缺少 host")
    try:
        # .port 是懒计算属性：非数字/越界端口在访问时抛 ValueError
        port = parsed.port
    except ValueError as exc:
        raise URLValidationError(f"非法端口：{exc}") from None
    if port is not None and not (1 <= port <= 65535):
        raise URLValidationError(f"非法端口：{port!r}")

    # IP 字面量：直接判定，无需 DNS
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        if not allow_private and not _is_public_ip(literal_ip):
            raise URLValidationError(f"拒绝非公网地址：{host}")
        return url
    if allow_private:
        return url

    # hostname：解析后所有地址都必须是公网（fail-closed）
    port = port or (443 if parsed.scheme == "https" else 80)
    if resolver is None:
        try:
            infos = await _resolve_host(host, port)
        except (OSError, UnicodeError) as exc:
            # 解析失败同样 fail-closed（docstring 承诺）
            raise URLValidationError(f"DNS 解析失败：{host}（{type(exc).__name__}）") from None
        addrs = {info[4][0] for info in infos}
    else:
        addrs = set(await resolver(host, port))
    if not addrs:
        raise URLValidationError(f"DNS 解析无结果：{host}")
    for addr in addrs:
        try:
            addr_ip = ipaddress.ip_address(str(addr).split("%")[0])
        except ValueError:
            raise URLValidationError(f"DNS 返回非法地址：{addr!r}") from None
        if not _is_public_ip(addr_ip):
            raise URLValidationError(f"拒绝解析到非公网地址的 host：{host} -> {addr}")
    return url
