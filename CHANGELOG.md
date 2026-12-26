# Changelog

所有重要阶段变更按时间倒序记录（每次合并 `main` 或完成关键里程碑时追加）。

## [v1.0.1] - 2026-12-26 (`fix/v1.0.1-backend-hardening` · Codex + Antigravity 联合后端审查加固)
- **严格零破坏 `v1.0` 冻结成果**：保留全部 4 个 Release 权重、`splits_v1.csv`（`data-v1`）及已发布 14 次 Test 指标，仅落地 19 项 `Safe` 后端可靠性、安全与交互正确性加固（另 5 项 `Frozen-Impact` 改进留痕于 `docs/design-decisions.md` D-17）。
- **冻结证据与人工复核防误覆盖（P0-01 / P2-02 / P2-09）**：`scripts/final_test_eval.py` 扩展受保护路径并在已有 `test_eval_audit.json` 时默认拒跑、强制重跑隔离至时间戳目录且默认保护 `release_weights/`；`evaluate_val_run` 默认改为只读权重；`scripts/failure_gallery.py` 重跑时按 `image_id` 自动保留已完成的人工复核评级与图注。
- **在线推理与 Grad-CAM 核心加固（P1-01/02/03/04/07/08 / P2-08/10 / P3-05）**：
  - CUDA 异常/OOM 回退改用独立 CPU `ModelBundle` 副本，彻底消除共享单例污染与 Grad-CAM 设备不匹配；
  - `ModelBundle` 增加 `threading.RLock`，`GradCAM` 改用 `torch.autograd.grad` 消除多会话 hook 串图与参数梯度污染（CPU 热态总耗时从 `104.8 ms` 降至 `86.4 ms`）；
  - 前端拆离概率缓存 `(img_sha1, ckpt_sha256)` 与 CAM 缓存 `(img_sha1, ckpt_sha256, target_class_idx)`，修复滑块翻转预测类别后仍展示旧类别热图的缺陷；恢复 4 位精确冻结阈值与 `constraint_met` 提示；
  - 统一 EXIF/16 位/RGBA 显示图管线、像素头预算拦截解压炸弹（≤ 40 MP / 8192px）与非有限数值阻断、文件版本感知权重缓存 + Release SHA256 校验、上传文件名 HTML 转义。
- **数据/训练/工程卫生加固（P1-05 / P2-06/07 / P3-01..04）**：`ChestXrayDataset` 与 `predict_split` 无条件强制 cache/split/checkpoint 三方 SHA1 校验；精确加权 CrossEntropy 轮次损失累计；早停忽略 NaN/Inf；`_base_` 循环继承检测与 `TORCH_HOME` 生效；`.npz`/`.pt`/`history.csv` 原子写盘；`latency.py` 恢复 CPU 线程数；`pyproject.toml` 升级至 `1.0.1` 并补齐核心依赖。
- **验证门禁升级**：新增 `tests/test_backend_hardening.py`（21 项零数据回归测试，完整覆盖 B1–B6 复审闭环与边缘场景），全量 `pytest -q` 升至 **`52 passed`**，GPU/CPU 双模式无头 `AppTest` 7/7 全通过（含官方 4 个 Release 权重零误报切换）。

## [v1.0] - 2026-12-20 (`w4-docs-release` 合并至 `main`，关闭 Issue #6，正式发布)
- **文档与交付封装定稿**：升级正式版 `README.md`（零数据体验指南 + 14 次 Test 汇总 + SHA256 表）、新增 Mitchell et al. 标准模型卡 `docs/model_card.md` 与 4 分 15 秒演示视频分镜脚本 `docs/video_script.md`；对齐 `ui_components.py` 对 `split_stats.json` 的键名读取。
- **GitHub Release `v1.0` 发布**：托管 4 个按最高 Val AUC 选出的代表性权重（`exp4_mobilenet_v2.pt`、`exp3_resnet18.pt`、`exp2_cnn_aug_wce.pt`、`exp1_simple_cnn.pt`，总计 `54.41 MB`，均通过 `weights_only=True` 与 SHA256 校验）。
- **课程报告定稿**：采用 Typst 排版生成 10 页理工科实验报告 PDF（正文 8 页 + 附录 A–D 2 页，`4.32 MB`，逐页目检通过），保存于本地交付目录（公开仓库 0 个人隐私信息）。

### 2026-12-20 (`w3-app-analysis` 合并至 `main`，关闭 Issue #5，通过过目关 4)
- **完整 3-Tab 黑曜石悬浮风格 Streamlit 应用**：新增 `.streamlit/config.toml`、`src/pneumo/app/{styles.py, ui_components.py}` 并升级 `streamlit_app.py` / `texts.py`，建立语义分色字体层级、暗色原生 Matplotlib 水平概率图+阈值线、`>99.9% / <0.1%` 概率截断、4 个 Release 模型切换、8 例脱敏 Test 演示样例（含盲测标签开关）、Grad-CAM 透明度实时重绘（与阈值滑块同享零 GPU 重算）、实时实验对比看板与 30 例交互失败画廊。
- **20 张 Grad-CAM 人工盲审完成（学术诚信，用户亲评并复核定稿）**：`outputs/summary/manual_review_20.csv`（A=3 / 15%、B=12 / 60%、C=5 / 25%、D=0）；预测正确组（TP+TN, N=10）伪影率 **`0%`**，预测错误组（FP+FN, N=10）伪影率 **`50%`**（其中 FN 漏诊组 C 高达 **`80%`**），并补全 20 条解剖/伪影图注。
- **验证门禁**：G4 `pytest -q` `31 passed`；GPU 与 CPU-only（`CUDA_VISIBLE_DEVICES="-1"`）双模式无头 `AppTest` 6/6 全通过、零弃用告警。

### 2026-12-19 (`w3-freeze-eval` 合并至 `main`，关闭 Issue #4)
- **唯一一次封存 Test 集评估（严格遵循 §4.6 纪律）**：`Test 评估执行于 2026-12-19 f28471e`（`v0.9-exp-freeze` 冻结门禁校验通过，对全部 14 次受控训练完成 Test 评估与 1,000 次 bootstrap 95% CI 估计）。
  - `Exp-1 SimpleCNN`（3 种子）：Test ROC-AUC `0.9921 ± 0.0011`，PR-AUC `0.9970`，Recall `95.06%`，Spec `95.70%`，F1 `96.68%`
  - `Exp-2 SimpleCNN+Aug+WCE`（3 种子）：Test ROC-AUC `0.9880 ± 0.0013`，PR-AUC `0.9953`，Recall `93.63%`，Spec `95.41%`，F1 `95.86%`
  - `Exp-3 ResNet18`（3 种子）：Test ROC-AUC `0.9942 ± 0.0004`，PR-AUC `0.9978`，Recall `96.43%`，Spec `97.04%`，F1 `97.63%`
  - `Exp-4 MobileNetV2`（3 种子）：Test ROC-AUC **`0.9951 ± 0.0009`**，PR-AUC **`0.9982`**，Recall `95.77%`，Spec `96.89%`，F1 `97.26%`
- **Release 代表性权重打包（按最高 Val AUC 选出，总计 54.41 MB）**：`outputs/release_weights/{exp1_simple_cnn,exp2_cnn_aug_wce,exp3_resnet18,exp4_mobilenet_v2}.pt` + `outputs/summary/release_weights_manifest.json` + `outputs/summary/test_eval_audit.json`。
- **全套实验图表与脱敏样例**：`scripts/make_figures.py` 自动生成 12 张出版级图表与全量 Test（N=832）三架构 Grad-CAM 肺野/四角能量统计 `cam_roi_stats.csv`，更新 `docs/report_assets.md`；`scripts/export_demo_samples.py` 导出 8 张脱敏 Test 演示样例至 `demo_samples/`。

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
