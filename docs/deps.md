# 依赖登记表

> 所有新增依赖必须在 PyPI / npm 核实存在性与锁定版本 API，并经确认后登记于本表。精确版本由 `ai/uv.lock` 锁定，每月集中评估升级一次。

## Python 运行时依赖（`ai/pyproject.toml`）

| 包名 | 锁定版本 | 所在模块 | 用途 | 不用它的替代方案 | 许可证 | PyPI 与 API 核实 | 登记日期 |
|---|---|---|---|---|---|---|---|
| `pydantic` | `2.14.4` | `gradsim_ai.contracts` 及全项目 | 契约数据模型、运行时校验、M1 导出 JSON Schema（ADR-001 冻结） | `dataclasses` + 手写校验（易漏边界、无自动 Schema 导出） | MIT | 是（`uv.lock` 锁定） | 2026-12-12 |
| `openai` | `3.67.0` | 仅 `gradsim_ai.llm_gateway` | OpenAI 兼容模型接入客户端，透传 `extra_body` 与 prefill 消息体（ADR-003 冻结） | `httpx` 手写客户端与异常解析（易踩边界坑） | Apache-2.0 | 是（`uv add openai` 锁定并通过 `inspect` 核验 API） | 2026-12-12 |

## Python 开发与质量关卡依赖（`ai/pyproject.toml` `[dependency-groups].dev`）

| 包名 | 锁定版本 | 所在模块 | 用途 | 不用它的替代方案 | 许可证 | PyPI 与 API 核实 | 登记日期 |
|---|---|---|---|---|---|---|---|
| `pytest` | `9.2.0` | `ai/tests` | 单元测试、契约测试、MockLLM 集成测试 | `unittest`（样板代码多、fixture 弱） | MIT | 是（`uv.lock` 锁定） | 2026-12-12 |
| `ruff` | `0.17.7` | 全局工具 | 代码静态检查与格式化（取代 flake8/isort/black） | flake8 + black + isort（多工具慢且配置分散） | MIT | 是（`uv.lock` 锁定） | 2026-12-12 |
| `pyright` | `1.1.414` | 全局工具 | 静态类型检查（`basic` 起步，与 VS Code Pylance 一致） | `mypy`（速度慢且与编辑器提示不一致） | MIT | 是（`uv.lock` 锁定） | 2026-12-12 |
| `import-linter` | `2.17` | 全局工具 | CI 强制检查包间依赖方向，防止跨层 import | 人工评审（易漏） | BSD-2-Clause | 是（`uv.lock` 锁定） | 2026-12-12 |
