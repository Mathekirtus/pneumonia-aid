# Changelog

所有重要阶段变更按时间倒序记录（每次合并 `main` 或完成关键里程碑时追加）。

## [Unreleased]

### 2026-12-17 (`data-v1` · `w1-data` 合并至 `main`，关闭 Issue #1)
- **数据划分正式冻结（`data-v1`）**：通过过目关 1 验收；`splits_v1.csv`（5,824 张去重后图像，3,117 位独立病人，Train 4,159 / Val 833 / Test 832，阳性率差 ≤ 0.1pp，SHA1 `7b0a35eb7add8408f3db039bb98750a9631010c4`）已冻结入主分支。
- **验证门禁**：G0 快速门禁 `2 passed`、G1 数据门禁 `8 passed`；5 张 EDA 与划分图目视核验通过。

### 2026-12-16 (`w1-data` · GitHub 远端仓初始化)
- **GitHub 远端就绪**：创建公开仓库 `https://github.com/Mathekirtus/pneumonia-aid`，推送 `main` 与 `w1-data`，并按 §6.1 建好 `P0/P1/P2` 标签、M1–M4 Milestones 及 6 个阶段总览 Issue（#1–#6）。

### 2026-12-15 (`w1-data` · W1 任务 1.1–1.4)
- **数据就绪**：匿名拉取 Kaggle `paultimothymooney/chest-xray-pneumonia` 至 `E:\datasets\chest_xray_pneumonia\raw\chest_xray\`，逐张校验 5,856 张胸片 100% 可读（`L` 5,573 / `RGB` 283），确认存在 `__MACOSX` 与嵌套 `chest_xray` 目录。
- **环境就绪**：配置用户级 `TORCH_HOME=E:\cache\torch` 与 `KAGGLE_CONFIG_DIR=E:\secrets\kaggle`；从 `cnn_lab_torch` 克隆项目专属环境 `E:\conda\envs\pneumonia_proj` 并补装依赖；通过 `scripts/check_env.py` 实机 GPU/bf16 自检。
- **仓库与契约冻结**：初始化 `E:\dev\pneumonia-aid` 仓库骨架、YAML 实验配置、pytest 门禁配置、PR 模板及核心文档（`requirements.md`、`interfaces.md` v1.0、`design-decisions.md`、`PROGRESS_LOG.md`）。
