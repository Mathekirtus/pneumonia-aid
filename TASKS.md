# Pneumonia-Aid 里程碑 Roadmap

> 本文件仅维护高阶里程碑（Roadmap），避免与 GitHub Issues 双源漂移。详细进展与实测记录见 `docs/PROGRESS_LOG.md`。
> **截止日期**：2027-01-11（周一）；**01-10 冻结 `v1.0`**，01-11 仅核对提交。

## 里程碑总览

- [x] **M1（W1：12-14 ～ 12-20）**：环境就绪 + 仓库与核心文档 + 数据去重/病人级划分冻结（`data-v1`）+ 内存缓存与训练引擎骨架
  - 分支：`w1-data`（PR #7 已合，Issue #1 已关）→ `w2-mvp`（1.7–1.8 已合入分支）
- [x] **M2（W2：12-21 ～ 12-27）**：**12-23 端到端 MVP（`v0.1-mvp`）** + 4 组实验首轮 + Grad-CAM + 14 次批量训练（`v0.5-exps` / `v0.9-exp-freeze`）
  - 分支：`w2-mvp`（PR #8 已合，Issue #2 已关）→ `w2-exps-gradcam`（已通过过目关 3，合并关闭 Issue #3）
- [x] **M3（W3：12-28 ～ 01-03）**：多种子聚合 + **12-29 实验冻结与一次性 Test 评估（`v0.9-exp-freeze`）** + 全部图表 + 完整 Streamlit UI + 失败案例分析（20 张人工复核）
  - 分支：`w3-freeze-eval`（PR #10 已合，Issue #4 已关）→ `w3-app-analysis`（已通过过目关 4，合并关闭 Issue #5）
- [x] **M4（W4：01-04 ～ 01-10）**：PDF 报告（正文 8 页 + 附录 4 项，`4.32 MB`）+ 实操视频脚本（`docs/video_script.md`）+ G5 干净复现演练 + GitHub Release `v1.0`
  - 分支：`w4-docs-release`（已合并关闭 Issue #6，发布 `v1.0`）
- [ ] **最终提交（01-11 周一）**：微信小程序「课程大作业」上传 `.pdf` + `.mp4` 两附件并核对保存

## W1 细项进度追踪

- [x] **1.4（提前完成，12-15）**：Kaggle 肺炎胸片数据集下载、解压与 5,856 张可读性校验完成
- [x] **1.1**：E 盘环境变量、克隆 `pneumonia_proj` 虚拟环境、补装依赖、`scripts/check_env.py`
- [x] **1.2**：本地仓库初始化、工程骨架、`pyproject.toml`、`.gitignore`、PR 模板、YAML 配置、`docs/PROGRESS_LOG.md`
- [x] **1.3**：`docs/requirements.md`、`docs/interfaces.md` v1.0、`docs/design-decisions.md` 初始条目
- [x] **1.5**：`scripts/check_raw.py` + `scripts/eda.py`（5 张 EDA/划分图 + sha1 去重与冲突检查）
- [x] **1.6**：`pneumo.data.parse` + `pneumo.data.build_splits` + `tests/test_data.py` 前半，通过 **过目关 1**，已合并 `main` 并打冻结标签 `data-v1`
- [x] **1.7**：`load_and_standardize` + `cache.py`（`cache_256_v1.npz`, 364.7 MB）+ `dataset.py` + `transforms.py` + `tests/test_data.py` 后半（13/13 通过）
- [x] **1.8**：`simple_cnn.py`（0.389M）+ `factory.py` + 训练引擎骨架（`SequentialLR` + `bf16` + `weights_only=True`）与 `--smoke` GPU 冒烟通过

## W2 细项进度追踪

- [x] **2.1**：训练引擎收尾（`sanitize_native` 修复 `np.float64` 子类坑 + Val 阈值自动回写）+ `tests/test_models.py`
- [x] **2.2**：`pneumo.evaluation.{metrics, thresholds, evaluate, summarize}` + `tests/test_eval_explain.py` 前半
- [x] **2.3**：Exp-1（种子 42）完整训练 + `pneumo.inference` + `tests/test_inference_api.py` + Streamlit MVP + `ARCHITECTURE.md` 初稿（已通过 **过目关 2**，合并 `main` 并打标签 `v0.1-mvp`）
- [x] **2.4–2.7**：Exp-2/3/4 首轮 + 自实现 Grad-CAM + GPU/CPU 延迟基准 + **4 组×3 种子 + Opt-A 共 14 次批量训练**全部通过 **过目关 3**，合并 `main` 并打 `v0.5-exps` 与 `v0.9-exp-freeze`

## W3 细项进度追踪

- [x] **3.1**：`scripts/final_test_eval.py` 唯一一次 Test 集评估 + 4 个代表性权重打包 + 汇总表回填（`Test 评估执行于 2026-12-19 f28471e`）
- [x] **3.2**：`scripts/make_figures.py`（12 张核心图 + 全量 Test Grad-CAM ROI 统计）+ `docs/report_assets.md` + `scripts/export_demo_samples.py`（8 张脱敏 Test 样例）
- [x] **3.3**：Streamlit 完整版（3 Tab + 4 模型切换 + Grad-CAM 透明度实时重绘 + 联动实验看板 + 失败案例交互画廊 + 合规页 + 修复柱状图与 `>99.9%`）
- [x] **3.4**：`scripts/failure_gallery.py`（30 例 FN/FP 画廊 + 20 张 Grad-CAM 人工复核拼图与空白评分表）
- [x] **3.5**：GPU/CPU 双模式无头 `AppTest` + 黑曜石视觉/语义分色升级 + 20 图人工盲审定稿（A=3/B=12/C=5/D=0）+ G4 `31 passed` → 已通过 **过目关 4** 并合并入 `main`

## W4 细项进度追踪

- [x] **4.1**：课程报告撰写与 PDF 导出（正文 8 页 + 附录 A–D 2 页 = 10 页，`4.32 MB`，含可点击 GitHub 与 Release 链接，通过 **过目关 5**）
- [x] **4.2**：演示视频分镜脚本与录屏操作清单 `docs/video_script.md`（待本人实机录屏验收）
- [x] **4.3**：G5 干净目录克隆复现演练（从线上 Release `v1.0` 拉取权重 + 跑通快速门禁 + CPU-only 无头启动验收）
- [x] **4.4**：正式版 `README.md` / `docs/model_card.md` / `CHANGELOG.md` 收尾，合并关闭 Issue #6，打 tag `v1.0` 并发布 GitHub Release `v1.0`（4 个权重共 54.41 MB + SHA256）
