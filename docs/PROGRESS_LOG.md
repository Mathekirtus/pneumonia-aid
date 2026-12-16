# Pneumonia-Aid 项目推进日志（Progress & Handoff Log）

> **用途**：本日志作为项目唯一连续推进记录（SSOT 辅助索引）。每次跨会话或跨天继续开发时，只需先读本文件，即可掌握当前分支、已完成任务、实测数据、产物路径、门禁状态与下一步精确动作。

---

## 当前项目快照（随时更新）

- **当前阶段**：W1（12-14 ～ 12-20）—— 环境、仓库骨架、核心文档与数据准备
- **当前分支**：`w1-data`（已同步推送至 `origin/w1-data`）
- **最新里程碑**：任务 `1.1–1.4`（含 GitHub 公开仓库、Milestones 与 Issue #1–#6）已全部完成
- **远端仓库地址**：https://github.com/Mathekirtus/pneumonia-aid （`PUBLIC`，SSH：`git@github.com:Mathekirtus/pneumonia-aid.git`）
- **下一硬节点**：**12-18 数据冻结（tag `data-v1`）** → **12-23 MVP（tag `v0.1-mvp`）** → **01-11 最终提交**
- **总项目规划书**：`E:\Z big homework doc\AI course project\project schdule\总项目规划书_胸部X光肺炎辅助筛查系统.md`（v1.1）

---

## 推进记录（按时间顺序）

### [2026-12-15] Session 01 — 数据集下载校验（任务 1.4）+ W1 环境/仓库/文档初始化（任务 1.1–1.3）

#### 1. 已完成工作与实测事实
- **任务 1.4（Kaggle 数据集下载与完整性校验）**：
  - 通过 Kaggle 官方公开下载接口匿名拉取 `paultimothymooney/chest-xray-pneumonia`，压缩包 `E:\datasets\chest_xray_pneumonia\chest-xray-pneumonia.zip`（2.294 GB，暂保留未删）。
  - 解压至 `E:\datasets\chest_xray_pneumonia\raw\chest_xray\`（17,591 条目，确认包含 `__MACOSX` 与嵌套重复目录 `chest_xray`）。
  - 逐张 Pillow `verify()` 校验规范目录 `raw\chest_xray\{train,val,test}`：
    - `train`: NORMAL `1,341` / PNEUMONIA `3,875`（小计 `5,216`）
    - `val`: NORMAL `8` / PNEUMONIA `8`（小计 `16`）
    - `test`: NORMAL `234` / PNEUMONIA `390`（小计 `624`）
    - **总计**：**5,856 张**，**0 张损坏**；PIL 模式分布：`L`（灰度）`5,573` 张、`RGB` `283` 张。
- **任务 1.1（E 盘环境与自检）**：
  - 设置用户级环境变量：`TORCH_HOME=E:\cache\torch`、`KAGGLE_CONFIG_DIR=E:\secrets\kaggle`。
  - 克隆 `E:\conda\envs\cnn_lab_torch` → `E:\conda\envs\pneumonia_proj`，补装 `streamlit seaborn tqdm pytest pyyaml kaggle`。
  - 编写 `scripts/check_env.py`（实测结果待本步运行后回填下方）。
- **任务 1.2（仓库骨架与工程配置）**：
  - 在 `E:\dev\pneumonia-aid` 初始化 Git 仓库（默认分支 `main`，开发分支 `w1-data`）。
  - 落盘：`pyproject.toml`、`requirements.txt`、`.gitignore`、`.gitattributes`、`LICENSE`、`.github/pull_request_template.md`、`configs/*.yaml`（含本地 `paths.yaml`）、`src/pneumo/*` 子包骨架、`tests/conftest.py`。
- **任务 1.3（核心文档冻结）**：
  - 编写 `README.md`、`TASKS.md`、`CHANGELOG.md`、`docs/requirements.md`、`docs/interfaces.md`（v1.0）、`docs/design-decisions.md`（D-01～D-08、D-14～D-16）、`docs/PROGRESS_LOG.md`。

#### 2. 本次实测输出与门禁记录
- **环境自检命令**：`E:\conda\envs\pneumonia_proj\python.exe scripts/check_env.py` → **`ALL CHECKS PASSED`**
  - Python：`3.11.18`（`E:\conda\envs\pneumonia_proj\python.exe`）
  - 核心库：`torch 2.11.0+cu128`、`torchvision 0.26.0+cu128`、`streamlit 1.68.0`、`sklearn 1.9.1`、`seaborn 0.13.2`、`pyyaml 6.0.4`、`tqdm 4.70.1`、`pytest 9.2.0`、`PIL 13.0.0`
  - 显卡与算力：`NVIDIA GeForce RTX 5070 Laptop GPU` | **`capability=(12, 0)`**（Blackwell sm_120 实测确认）| 显存空闲 `6.83 GB / 7.96 GB`
  - 混合精度验证：GPU `bf16` 矩阵乘相对误差 `0.002869`（`< 1e-2` 通过）
  - 路径与凭据：`TORCH_HOME=E:\cache\torch`、`KAGGLE_CONFIG_DIR=E:\secrets\kaggle`、`DATA_ROOT=E:\datasets\chest_xray_pneumonia`、`RAW_ROOT=E:\datasets\chest_xray_pneumonia\raw\chest_xray`（全部存在）
- **可编辑安装与依赖锁定**：`pneumo 0.1.0` 已以 `-e .` 安装，`requirements-lock.txt` 已冻结（144 行）。
- **配置校验**：`configs/exp1`～`exp4`、`opt_a1/a2`、`data.yaml`、`paths.yaml` 全部通过 `pneumo.config` 合并解析校验。
- **暂留未删文件**：原始数据集压缩包 `E:\datasets\chest_xray_pneumonia\chest-xray-pneumonia.zip`（2.294 GB）与 `raw\chest_xray\` 内的 `__MACOSX` / 嵌套 `chest_xray` 保留只读未删。

#### 3. 下一步待办（精确衔接）
1. **任务 1.5**：编写并运行 `scripts/check_raw.py`（统计 `sha1` 重复副本与冲突标签）与 `scripts/eda.py`（生成 4 张 EDA 图），回填 `D-03` 实测数据。
2. **任务 1.6**：实现 `pneumo.data.parse`、`pneumo.data.build_splits` 与 `tests/test_data.py` 前半，产出 `splits_v1.csv` 与 `split_stats.json`，进入 **过目关 1** 等用户确认后冻结（tag `data-v1`）。

---

### [2026-12-16] Session 02 — GitHub 远端仓库、Milestones 与 Issues 初始化（任务 1.2 收尾）

#### 1. 已完成工作
- 创建公开 GitHub 仓库：https://github.com/Mathekirtus/pneumonia-aid （默认分支 `main`，可见性 `PUBLIC`）。
- 关联 `origin`（`git@github.com:Mathekirtus/pneumonia-aid.git`），成功推送 `main`（`e64d86f`）与 `w1-data`（`3cfb85e`）。
- 创建优先级标签：`P0`、`P1`、`P2`。
- 创建 4 个 Milestones：`M1`（12-20）、`M2`（12-27）、`M3`（01-03）、`M4`（01-10）。
- 创建 6 个总览 Issue（#1–#6），分别对应 `w1-data`、`w2-mvp`、`w2-exps-gradcam`、`w3-freeze-eval`、`w3-app-analysis`、`w4-docs-release`，并在 Issue #1 中已勾选 1.1–1.4。

#### 2. 下一步待办
- 留在 `w1-data` 分支继续完成 **W1 任务 1.5（`check_raw.py` + `eda.py`）与 1.6（`parse.py` + `build_splits.py` + `test_data.py` 前半）**，完成后停在 **过目关 1** 请用户验收再冻结 `data-v1`。
