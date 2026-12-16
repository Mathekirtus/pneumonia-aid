# Pneumonia-Aid 里程碑 Roadmap

> 本文件仅维护高阶里程碑（Roadmap），避免与 GitHub Issues 双源漂移。详细进展与实测记录见 `docs/PROGRESS_LOG.md`。
> **截止日期**：2027-01-11（周一）；**01-10 冻结 `v1.0`**，01-11 仅核对提交。

## 里程碑总览

- [ ] **M1（W1：12-14 ～ 12-20）**：环境就绪 + 仓库与核心文档 + 数据去重/病人级划分冻结（`data-v1`）+ 内存缓存与训练引擎骨架
  - 分支：`w1-data`（#1）→ `w2-mvp`（#2 前半）
- [ ] **M2（W2：12-21 ～ 12-27）**：**12-23 端到端 MVP（`v0.1-mvp`）** + 4 组实验首轮 + Grad-CAM + 12-27 夜间批量（`v0.5-exps`）
  - 分支：`w2-mvp`（#2 后半）→ `w2-exps-gradcam`（#3）
- [ ] **M3（W3：12-28 ～ 01-03）**：多种子聚合 + **12-29 实验冻结与一次性 Test 评估（`v0.9-exp-freeze`）** + 全部图表 + 完整 Streamlit UI + 失败案例分析（20 张人工复核）
  - 分支：`w3-freeze-eval`（#4）→ `w3-app-analysis`（#5）
- [ ] **M4（W4：01-04 ～ 01-10）**：PDF 报告（5–8 页正文 + 附录 4 项）+ 实操视频（3–5 分钟，≤ 85 MB）+ G5 干净复现演练 + GitHub Release `v1.0`
  - 分支：`w4-docs-release`（#6）
- [ ] **最终提交（01-11 周一）**：微信小程序「课程大作业」上传 `.pdf` + `.mp4` 两附件并核对保存

## W1 细项进度追踪

- [x] **1.4（提前完成，12-15）**：Kaggle 肺炎胸片数据集下载、解压与 5,856 张可读性校验完成
- [x] **1.1**：E 盘环境变量、克隆 `pneumonia_proj` 虚拟环境、补装依赖、`scripts/check_env.py`
- [x] **1.2**：本地仓库初始化、工程骨架、`pyproject.toml`、`.gitignore`、PR 模板、YAML 配置、`docs/PROGRESS_LOG.md`
- [x] **1.3**：`docs/requirements.md`、`docs/interfaces.md` v1.0、`docs/design-decisions.md` 初始条目
- [x] **1.5**：`scripts/check_raw.py` + `scripts/eda.py`（5 张 EDA/划分图 + sha1 去重与冲突检查）
- [ ] **1.6**：`pneumo.data.parse` + `pneumo.data.build_splits` + `tests/test_data.py` 前半（代码与 G1 已完成，待 **过目关 1** 确认后合并 `main` 并打 tag `data-v1`）
- [ ] **1.7**：`load_and_standardize` + `cache.py` + `dataset.py` + `transforms.py` + `tests/test_data.py` 后半（含 16 位图断言）
- [ ] **1.8**：`simple_cnn.py` + `factory.py` + 训练引擎骨架与 `--smoke` 冒烟
