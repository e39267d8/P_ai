# AGENTS.md

本文件为 AI 编程工具的规则入口，仅列硬性红线、常用命令与文档索引，不复制规范全文。

## 硬性红线

1. **依赖方向不可破坏**：`apps/* → pipeline → (gate | llm_gateway | obs) → contracts`；`contracts` 零内部依赖；仅 `apps/*` 可读取环境变量与密钥。
2. **AI 永不直接改状态**：模型只在调用方给出的 `allowed_intents` 和 `allowed_facts` 内选择，不输出任何数值（见 ADR-002）。
3. **契约与配置优先**：模块间传 pydantic 模型或 dataclass，不传裸 dict；数值、文本、提示词、模型名不硬编码进代码。
4. **密钥与日志安全**：禁止提交 `.env` 或真实密钥；运维日志禁止记录 API Key、完整提示词（dev debug 除外）和玩家原文。
5. **测试零外部调用**：`pytest` 一律使用 `MockLLM`，禁止调用真实模型 API，也不依赖 `.env`。
6. **考卷与提示词**：修改提示词、模型或门控规则必须重跑考卷并附前后对比；考卷题目严禁进入提示词示例或训练数据。
7. **依赖核实**：新增依赖前必须核实 PyPI 存在性与锁定版本 API，并登记到 `docs/deps.md`。
8. **安全底线**：内容安全过滤与真实危机识别为 P0 功能，任何版本不可关闭。

## 常用命令

- 全套检查（与 CI 同源）：`.\scripts\check.ps1`（Linux/macOS：`bash scripts/check.sh`）
- 仅跑测试：`cd ai && uv run pytest`
- 代码检查：`cd ai && uv run ruff check && uv run ruff format --check`
- 类型检查：`cd ai && uv run pyright`
- 依赖方向检查：`cd ai && uv run lint-imports`

## 文档索引（唯一真相源）

- 协作规范：[docs/specs/协作规范_v1.0.md](docs/specs/协作规范_v1.0.md)
- 工程基线包：[docs/specs/工程基线包_v0.1.md](docs/specs/工程基线包_v0.1.md)
- 策划骨架：[docs/specs/研究生模拟器_策划骨架_v0.3.md](docs/specs/研究生模拟器_策划骨架_v0.3.md)（历史版本：[v0.2](docs/specs/研究生模拟器_策划骨架_v0.2.md)）
- 架构决策：[docs/adr/adr-001.md](docs/adr/adr-001.md) | [docs/adr/adr-008.md](docs/adr/adr-008.md)
- 治理表：[docs/risks.md](docs/risks.md) | [docs/tech-debt.md](docs/tech-debt.md) | [docs/deps.md](docs/deps.md)
