# Changelog

所有重要阶段变更按时间倒序记录（每次合并 `main` 或完成关键里程碑时追加）。

## [Unreleased]

### 2026-12-15 (`w1-data` · W1 任务 1.1–1.4)
- **数据就绪**：匿名拉取 Kaggle `paultimothymooney/chest-xray-pneumonia` 至 `E:\datasets\chest_xray_pneumonia\raw\chest_xray\`，逐张校验 5,856 张胸片 100% 可读（`L` 5,573 / `RGB` 283），确认存在 `__MACOSX` 与嵌套 `chest_xray` 目录。
- **环境就绪**：配置用户级 `TORCH_HOME=E:\cache\torch` 与 `KAGGLE_CONFIG_DIR=E:\secrets\kaggle`；从 `cnn_lab_torch` 克隆项目专属环境 `E:\conda\envs\pneumonia_proj` 并补装依赖；通过 `scripts/check_env.py` 实机 GPU/bf16 自检。
- **仓库与契约冻结**：初始化 `E:\dev\pneumonia-aid` 仓库骨架、YAML 实验配置、pytest 门禁配置、PR 模板及核心文档（`requirements.md`、`interfaces.md` v1.0、`design-decisions.md`、`PROGRESS_LOG.md`）。
