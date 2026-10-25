# 发布与版本

## 版本策略

SemVer + [Keep a Changelog](https://keepachangelog.com/)（见仓库根 CHANGELOG.md）。

**Breaking 变更清单**（0.1.0 → 0.2.0）：

- 引擎子类契约：实现 `_search`/`_extract`（模板方法），`search`/`extract` 为最终入口（直接覆盖会绕过重试/熔断层）
- HTTP 异常归一化：httpx 异常变为 `TransientProviderError`/`PermanentProviderError`
- `SearchRequest` 严格化：query 1-4096、max_iters 1-50、benchmark 白名单、未知字段 422
- SSE error 事件脱敏：`detail` 恒为通用文案，新增 `error_id` 字段
- FetchNode 默认拒绝私网 URL（`allow_private_urls=True` 逃生阀）

## 发布流程

```bash
# 1. 更新 CHANGELOG.md（Unreleased → 版本号 + 日期）与 pyproject version
# 2. 全量验收
pytest tests --cov=search_harness --cov-fail-under=90
ruff check src tests experiments
mkdocs build --strict

# 3. 文档站点（GitHub Pages；CI 只做 build-check，部署为手动）
mkdocs gh-deploy --force

# 4. tag + GitHub Release（release notes 引用 CHANGELOG 条目）
git tag v0.2.0 && git push origin v0.2.0
```

## trace schema 版本

schema 演进与包版本解耦（见 observability.md 迁移政策）：破坏性变更升
`schema_version`，与语义化版本各自独立推进。
