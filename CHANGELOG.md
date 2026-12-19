# Changelog

所有重要阶段变更按时间倒序记录（每次合并 `main` 或完成关键里程碑时追加）。

## [Unreleased]

### 2026-12-19 (`v0.5-exps` & `v0.9-exp-freeze` · `w2-exps-gradcam` 合并至 `main`，关闭 Issue #3)
- **实验正式冻结（`v0.9-exp-freeze`，提前 10 天）**：通过过目关 3 全量 Val 体检（14 次受控实验 0 失败、0 异常种子，Val ROC-AUC：Exp-1 `0.9876±0.0003`、Exp-2 `0.9859±0.0008`、Exp-3 ResNet18 `0.9952±0.0007`、Exp-4 MobileNetV2 `0.9949±0.0003` & F1 `0.9853±0.0035`）。
- **新增核心模块**：自实现 fp32 Grad-CAM（`explain/{gradcam,overlay}.py`）、GPU/CPU 单图延迟基准（`evaluation/latency.py`）、幂等批量训练脚本（`scripts/run_all_experiments.ps1`）及 D-10/D-11/D-13 决策留痕；G4 全量门禁 `31 passed`。

### 2026-12-18 (`v0.1-mvp` · `w2-mvp` 合并至 `main`，关闭 Issue #2)
- **端到端 MVP 达成（`v0.1-mvp`，提前 5 天）**：完成 `load_and_standardize`（16 位安全）、`cache_256_v1.npz`（364.7 MB）、`SimpleCNN`（0.389M）、`SequentialLR` + `bf16` 训练引擎、Val 3 档阈值回写、`pneumo.inference` 推理契约与 Streamlit MVP 前端。
- **Exp-1 基线实测（RTX 5070 `bf16`）**：30 轮 3.67 分钟、峰值显存 711 MB、Val ROC-AUC `0.9876`、PR-AUC `0.9888`、平衡阈值 `0.8135`（Recall `96.71%` / Spec `96.46%`）；热态单图推理 `6.8–10.7 ms`。
- **验证门禁**：G0 `18 passed`、G4 全量 `27 passed`；Streamlit 真实上传推理验证通过。

### 2026-12-17 (`data-v1` · `w1-data` 合并至 `main`，关闭 Issue #1)
- **数据划分正式冻结（`data-v1`）**：通过过目关 1 验收；`splits_v1.csv`（5,824 张去重后图像，3,117 位独立病人，Train 4,159 / Val 833 / Test 832，阳性率差 ≤ 0.1pp，SHA1 `7b0a35eb7add8408f3db039bb98750a9631010c4`）已冻结入主分支。
- **验证门禁**：G0 快速门禁 `2 passed`、G1 数据门禁 `8 passed`；5 张 EDA 与划分图目视核验通过。

### 2026-12-16 (`w1-data` · GitHub 远端仓初始化)
- **GitHub 远端就绪**：创建公开仓库 `https://github.com/Mathekirtus/pneumonia-aid`，推送 `main` 与 `w1-data`，并按 §6.1 建好 `P0/P1/P2` 标签、M1–M4 Milestones 及 6 个阶段总览 Issue（#1–#6）。

### 2026-12-15 (`w1-data` · W1 任务 1.1–1.4)
- **数据就绪**：匿名拉取 Kaggle `paultimothymooney/chest-xray-pneumonia` 至 `E:\datasets\chest_xray_pneumonia\raw\chest_xray\`，逐张校验 5,856 张胸片 100% 可读（`L` 5,573 / `RGB` 283），确认存在 `__MACOSX` 与嵌套 `chest_xray` 目录。
- **环境就绪**：配置用户级 `TORCH_HOME=E:\cache\torch` 与 `KAGGLE_CONFIG_DIR=E:\secrets\kaggle`；从 `cnn_lab_torch` 克隆项目专属环境 `E:\conda\envs\pneumonia_proj` 并补装依赖；通过 `scripts/check_env.py` 实机 GPU/bf16 自检。
- **仓库与契约冻结**：初始化 `E:\dev\pneumonia-aid` 仓库骨架、YAML 实验配置、pytest 门禁配置、PR 模板及核心文档（`requirements.md`、`interfaces.md` v1.0、`design-decisions.md`、`PROGRESS_LOG.md`）。
