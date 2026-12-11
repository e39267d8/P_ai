# 研究生模拟器（GradSim）

一款以模拟电脑桌面为界面的中国式研究生生存模拟游戏（M0 技术验证阶段）。

## 当前阶段（M0）目标

用命令行跑通「导师（青椒型）学期目标会」和「师姐解读」两个 AI 高光场景，建立 30 题考卷完成模型选型，并在 `spikes/` 中用数值模拟检验实验系统节奏。

## 快速开始

前置环境：Python 3.12+、[uv](https://docs.astral.sh/uv/)、Git。

```powershell
# 运行与 CI 一致的全套本地检查
.\scripts\check.ps1
```

Linux / macOS：

```bash
bash scripts/check.sh
```

## 目录导航

- `ai/`：Python 3.12（uv）AI 服务与流水线（M0 全部正式代码所在）
- `content/`：人设卡、场景、事件、数值表（JSON）
- `prompts/`：带版本号的提示词模板
- `config/`：按环境区分的模型路由与超时配置
- `scripts/`：本地检查脚本（与 CI 同源）
- `spikes/`：限时探针代码（不直接并入主干）
- `docs/adr/`：架构决策记录
- `docs/specs/`：策划骨架、协作规范与工程基线包
- `docs/risks.md`、`docs/tech-debt.md`、`docs/deps.md`：治理表
