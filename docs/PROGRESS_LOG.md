# Pneumonia-Aid 项目推进日志（Progress & Handoff Log）

> **用途**：本日志作为项目唯一连续推进记录（SSOT 辅助索引）。每次跨会话或跨天继续开发时，只需先读本文件，即可掌握当前分支、已完成任务、实测数据、产物路径、门禁状态与下一步精确动作。

---

## 当前项目快照（随时更新）

- **当前阶段**：W3（12-28 ～ 01-03）—— 一次性 Test 评估、自动出图、完整版前端与失败分析
- **当前分支**：`w3-freeze-eval`（从 `main` @ `v0.9-exp-freeze` 切出）
- **最新里程碑**：**过目关 3 通过**，`w2-exps-gradcam` 合并入 `main`（Issue #3 已关），推送 **`v0.5-exps`** 与实验冻结标签 **`v0.9-exp-freeze`**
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

---

### [2026-12-16] Session 03 — W1 任务 1.5 & 1.6 完成（数据校验、EDA、去重与分组划分，停在过目关 1）

#### 1. 已完成代码与产物
- `src/pneumo/data/parse.py`：实现 `parse_filename`（补齐肺炎可选后缀 `(?:_\d+)?`，实现 100.00% 解析）与 `scan_canonical_raw`。
- `scripts/check_raw.py` → `outputs/summary/raw_check.json`：只读全量校验 5,856 张原图。
- `src/pneumo/data/build_splits.py` → `data/splits/{splits_v1.csv, duplicates_removed.csv, SPLITS_SHA1.txt, split_stats.json}`：先按 `sha1` 全局去重，再用 `StratifiedGroupKFold` 完成病人级分组分层划分。
- `scripts/eda.py` → `outputs/figures/eda_{class_distribution, resolution, images_per_patient, samples_grid, split_stats}.png`（5 张高清图已逐张人工目视核验无乱码与遮挡）。
- `tests/test_data.py`：实现 G0 单元测试（2 项）与 G1 数据防泄漏集成测试（6 项）。
- `docs/design-decisions.md`：回填 `D-03` 全部实测数值。

#### 2. 关键实测数值（可直接用于报告 §3）
- **原始扫描**：5,856 张，0 损坏，`L` 5,573 / `RGB` 283；`patient_key` 唯一数 3,118，**解析率 100.00%（0 未解析）**；原 `train ∩ test` 跨目录同名 `P:` 病人 **170 位**；多亚型病人 979 位；肺炎病人 66.3% 有多张胸片（最多 31 张）。
- **SHA1 精确去重（D-15）**：发现 **30 组共 32 张字节完全相同副本**（含跨 `patient_key` 重复如 `NORMAL2-IM-0095` 与 `NORMAL2-IM-0096`），**0 组标签冲突**；去重后保留 **5,824 张**、**3,117 位独立病人**。
- **新划分结果（`chosen_seed=2026`，`SPLITS_SHA1=7b0a35eb7add8408f3db039bb98750a9631010c4`）**：
  - `train`：4,159 张（71.41%），2,221 人，阳性率 **72.88%**（`normal 1128 / bacteria 1971 / virus 1060`）
  - `val`：833 张（14.30%），447 人，阳性率 **72.87%**（`normal 226 / bacteria 395 / virus 212`）
  - `test`：832 张（14.29%），449 人，阳性率 **72.96%**（`normal 225 / bacteria 394 / virus 213`）
  - 阳性率与三亚型占比偏差均 ≤ 0.1pp（远优于 ≤ 3pp 阈值）。
- **EDA 重要发现**：NORMAL 与 PNEUMONIA 原始宽高比中位数分别为 **1.23 vs 1.49**，且肺炎组分辨率整体偏低并常见电极线/`R` 标记，后续在 §4.5 Grad-CAM 捷径学习分析中重点验证。
- **门禁状态**：
  - G0 快速门禁：`pytest -q -m "not gpu and not data and not slow"` → **2 passed**（1.38s）
  - G1 数据门禁：`pytest -q tests/test_data.py` → **8 passed**（1.48s）

#### 3. 下一步待办（过目关 1 通过后）
- 已于 2026-12-17 通过过目关 1：`w1-data` 合并入 `main`，推送冻结标签 `data-v1`，关闭 Issue #1，并切出分支 `w2-mvp` 执行任务 1.7–1.8。

---

### [2026-12-17] Session 04 — 过目关 1 冻结 `data-v1` + W1 任务 1.7 & 1.8 完成（M1 达成）

#### 1. 冻结与分支演进
- 创建并 Squash 合并 PR #7（`a77ec64`），自动关闭 Issue #1，删除远端/本地 `w1-data`。
- 推送冻结标签 **`data-v1`** 至 `origin`，切出新开发分支 **`w2-mvp`**。

#### 2. 任务 1.7 & 1.8 代码与实测结果
- **`src/pneumo/data/{transforms.py, cache.py, dataset.py}`**：
  - 实现 `load_and_standardize`（D-14：16/32 位灰度 min-max 归一防全白 + `max==min` 抛 `InvalidImageError`；RGBA/LA 黑底合成；P→RGB→L；双线性 256×256）与 `build_transforms`（D-05/D-07/D-16）。
  - 生成 `E:\datasets\chest_xray_pneumonia\cache\cache_256_v1.npz`：`shape=(5824, 256, 256)`、`uint8`、**364.7 MB**、耗时 **28.2s**，采用定长 Unicode `image_ids`（规避 Pandas 3.x object dtype，100% 兼容 `np.load(..., allow_pickle=False)`）。
  - 实现共享内存 `ChestXrayCache`、`ChestXrayDataset`（支持 `--smoke` 分层子采样防单类 AUC 异常与 `compute_balanced_class_weights`）。
- **`src/pneumo/models/{simple_cnn.py, factory.py}` & `src/pneumo/training/{early_stop.py, engine.py, train.py}`**：
  - `SimpleCNN` 参数量实测 **389,410（0.389M）**，保留池化前 `block4_relu`（28×28 非 inplace）作为 Grad-CAM 目标层；`factory.py` 已支持 `simple_cnn / resnet18 / mobilenet_v2` 与差分学习率分组。
  - 训练引擎完整实现 `SequentialLR`（实测 30 epoch：`ep1=1.00e-4 → ep2=1.00e-3 → ep30=2.93e-6 → after30=0.00`）、`bf16` 混合精度、`EarlyStopping`、`history.csv` 与 `weights_only=True` 原生类型安全 Checkpoint。
- **门禁与冒烟实测**：
  - G0 快速门禁：`pytest -q -m "not gpu and not data and not slow"` → **6 passed**（2.40s）
  - G1 全量数据门禁：`pytest -q tests/test_data.py` → **13 passed**（2.84s，含 16 位防白、除零异常、缓存与原图逐像素一致断言）
  - `--smoke` GPU 冒烟（2 epoch，64 train + 64 val，RTX 5070 `bf16`）：Epoch 1 耗时 1.05s，Epoch 2 稳态 **0.15s**，峰值显存 **711 MB**；`best.pt` 经 `torch.load(..., weights_only=True)` 重载前向 `(2, 2)` 通过，无 CUDA 确定性警告刷屏。

#### 3. 下一步待办（W2 任务 2.1–2.3 → 目标 12-23 过目关 2 MVP）
- 已于 2026-12-17 全部完成并停在过目关 2。

---

### [2026-12-17] Session 05 — W2 任务 2.1–2.3 完成（Exp-1 全量训练 + 推理契约 + Streamlit MVP，停在过目关 2）

#### 1. 已完成代码与产物
- **`src/pneumo/evaluation/{metrics.py, thresholds.py, evaluate.py, summarize.py}`**：实现医学全指标（含 Sensitivity/Specificity）、仅 Val 3 档单调阈值选择（保证 `high_sensitivity <= balanced <= high_specificity`）、Val 自动评估回写 `best.pt` 及 `outputs/summary/experiments_summary{,_agg}.csv`。
- **`src/pneumo/inference/{validate.py, api.py, __init__.py}`**：实现 §5.3 全套输入容错（20 MB / 128 px / 损坏图阻断；彩色/宽高比/16位/儿科域外提示）、共用 `load_and_standardize` + `eval_transform`（D-16 逐像素锁死）、GPU 异常 CPU 回退与 `decide()` 零重算分离。
- **`src/pneumo/app/{texts.py, streamlit_app.py}`**：实现 Streamlit 极简 MVP（常驻免责横幅、真实权重缓存加载、会话推理缓存、阈值滑块与 3 档预设实时联动、概率柱状图与耗时拆分）。
- **`tests/{test_models.py, test_eval_explain.py, test_inference_api.py}`**：补齐 4 文件完整骨架测试（含 `np.float64` 原生类型严检、D-16 逐像素一致锁、GPU 耗时 < 500 ms 断言）。
- **`ARCHITECTURE.md`** 初稿、`README.md` MVP 运行说明、`docs/design-decisions.md`（回填 D-09、D-12）。

#### 2. Exp-1 基线实测数据（`exp1_simple_cnn_s42_20261217-062949`，RTX 5070 `bf16`）
- **算力实测（D-12）**：每 epoch **7.0–7.8 秒**，30 轮总计 **3.67 分钟**，峰值显存 **711 MB**。
- **Val 验证集表现**（最佳 Epoch 28）：
  - **Val ROC-AUC = `0.9876`** | **Val PR-AUC = `0.9888`**
  - Val 平衡阈值 = **`0.8135`**（未加权 CE 受 72.9% 多数类偏置影响右移）：**Val Recall = `96.71%`**、**Val Specificity = `96.46%`**（单点即同时满足 ≥95% 召回与 ≥90% 特异约束）。
- **真推理与前端实测**：
  - `Val NORMAL` (`NORMAL_IM-0016-0001`)：`P(pneu)=0.0143` → `NORMAL`（冷启动 `223.9 ms` CUDA）
  - `Val PNEUMONIA` (`PNEU_person1029_bacteria_2961`)：`P(pneu)=1.0000` → `PNEUMONIA`（热态 **`6.8 ms`** CUDA）
  - Streamlit 无头 `AppTest` 启动 0 异常，正确加载 Exp-1 权重与默认阈值 `0.8135`。
- **门禁状态**：
  - G0 快速门禁：`pytest -q -m "not gpu and not data and not slow"` → **18 passed**（2.59s）
  - G4 全量门禁：`pytest -q` → **27 passed**（3.60s）

#### 3. 下一步待办（过目关 2 通过后）
- 已于 2026-12-18 通过过目关 2：`w2-mvp` 合并入 `main`，推送 `v0.1-mvp` 标签，关闭 Issue #2，并切出分支 `w2-exps-gradcam` 执行任务 2.4–2.7。
- 过目关 2 实测附记：用户在前端上传 Val 正常图 `IM-0022-0001.jpeg`（1300×617，宽高比 2.11）时命中 Exp-1 全验证集 8 张误报中的 #1（P=1.0000），与 W1 EDA 发现的宽高比偏置高度吻合；同时发现 `st.bar_chart` 暗色空白与 `100.0%` 过度自信展示问题，记入 W3 完整 UI 优化清单。

---

### [2026-12-18] Session 06 — 过目关 2 合并 `v0.1-mvp` + W2 任务 2.4–2.7 完成（14 次实验 + Grad-CAM + 延迟，停在过目关 3）

#### 1. 合并与新代码产物
- PR #8 Squash merge 入 `main`（`fe76f72`），关闭 Issue #2，推送 `v0.1-mvp` 标签；切出 `w2-exps-gradcam`。
- `src/pneumo/explain/{gradcam.py, overlay.py}`：自实现 fp32 Grad-CAM（`forward hook` + `tensor.register_hook`，防 inplace ReLU 冲突与零梯度 NaN）、jet 原图叠加、`cam_roi_ratio` 与 `cam_corner_ratio`。
- `src/pneumo/evaluation/latency.py`：GPU（CUDA 同步）与 CPU（8 线程）batch=1 warmup=20 / iters=200 延迟基准。
- `scripts/run_all_experiments.ps1`：幂等全量批量实验脚本（4 组 × 3 种子 `[42, 2026, 7]` + Opt-A 种子 42）。
- 补全 `tests/test_eval_explain.py`（3 模型 Grad-CAM + 零梯度 + hook 清理）与 `tests/test_inference_api.py`（`with_cam=True` 端到端与 GPU 耗时 < 500 ms）。
- 补齐 `docs/design-decisions.md` 中的 D-10、D-11、D-12（全量算力）、D-13。

#### 2. 全部 14 次实验 Val 实测汇总（`outputs/summary/experiments_summary_agg.csv`，严格 0 Test 接触）
- `exp1`（SimpleCNN 基线，3 种子）：Val AUC **`0.9876 ± 0.0003`** | PR-AUC `0.9907 ± 0.0032` | F1 `0.9761 ± 0.0027` | 0.39M (1.5 MB) | GPU `0.50 ms` / CPU `5.84 ms`
- `exp2`（SimpleCNN 增强+加权，3 种子）：Val AUC **`0.9859 ± 0.0008`** | PR-AUC **`0.9934 ± 0.0009`** | F1 `0.9681 ± 0.0057` | GPU `0.50 ms` / CPU `5.84 ms`
- `exp3`（ResNet18 微调，3 种子）：Val AUC **`0.9952 ± 0.0007`** | PR-AUC **`0.9981 ± 0.0004`** | F1 `0.9783 ± 0.0070` | 11.18M (42.7 MB) | GPU `2.06 ms` / CPU `11.69 ms`
- `exp4`（MobileNetV2 微调，3 种子）：Val AUC **`0.9949 ± 0.0003`** | PR-AUC **`0.9975 ± 0.0008`** | **F1 `0.9853 ± 0.0035`**（Recall `97.80%` / Spec `98.08%`）| **2.23M (8.7 MB)** | GPU `3.69 ms` / **CPU `7.96 ms`**
- `opt_a1`（仅增强，s42）：Val AUC `0.9856` | PR-AUC `0.9925`；`opt_a2`（仅加权，s42）：Val AUC `0.9875` | PR-AUC `0.9941`
- **Grad-CAM Val 目视核验（`outputs/figures/val_gradcam_check.png`）**：清晰捕捉到 `Exp-1` 盯电极片/导管/`R` 标记的捷径现象（`person1029` ROI 51%），而 `Exp-4 MobileNetV2` 稳定聚焦肺野实变区（ROI 75%）。
- **门禁状态**：G4 全量 `pytest -q` → **31 passed**。

#### 3. 下一步待办（过目关 3 通过后）
1. 合并 `w2-exps-gradcam` 至 `main`（关闭 Issue #3），打 `v0.5-exps` 与实验冻结标签 **`v0.9-exp-freeze`**。
2. 切出 `w3-freeze-eval`，编写并运行**唯一一次** `scripts/final_test_eval.py --all-runs`（带 `v0.9-exp-freeze` tag 门禁检查），生成全套报告图表 `scripts/make_figures.py` + `docs/report_assets.md` + 导出 8 张 Test 演示样例 `demo_samples/`。
3. 切出 `w3-app-analysis`，升级 Streamlit 完整版（含 3 Tab、Grad-CAM 透明度滑块、模型切换、实验看板、修复 `st.bar_chart` 空白与 `>99.9%` 格式）并生成 20 张 Grad-CAM 人工复核拼图 → 停在 **【过目关 4】**。

---

### [2026-12-19] Session 07 — 过目关 3 冻结 + W3 任务 3.1 & 3.2（唯一一次 Test 评估 + 12 张实验图表 + 8 张脱敏演示样例）

#### 1. 合并冻结与封存评估产物
- PR #9 Squash merge 入 `main`（`f28471e`），关闭 Issue #3，推送 `v0.5-exps` 与 `v0.9-exp-freeze` 标签；切出 `w3-freeze-eval`。
- `scripts/final_test_eval.py --all-runs`：`Test 评估执行于 2026-12-19 f28471e`（校验 `v0.9-exp-freeze` 存在且工作树无实验源码变更），生成全部 14 次 runs 的 `metrics_test.json` / `predictions_test.csv`、聚合汇总表 `outputs/summary/experiments_summary{,_agg}.csv`、`test_eval_audit.json`、`release_weights_manifest.json` 及 4 个按最高 Val AUC 选出的代表性权重（合计 54.41 MB，位于 `outputs/release_weights/`，git-ignored）。
- `scripts/export_demo_samples.py`：从 Test 集导出 8 张匿名演示样本（`demo_samples/sample_01.jpeg`..`sample_08.jpeg` + `manifest.csv`，覆盖 2 张正常、1 张细菌、1 张病毒、2 张边界、1 张 FN、1 张 FP）。
- `scripts/make_figures.py`：生成 12 张出版级 PNG 图表、全量 Test（N=832 × 3 架构）Grad-CAM 空间能量统计 `outputs/summary/cam_roi_stats.csv`，以及 `docs/report_assets.md`；全部图表均经 `read_file` 逐张目检并修复了柱顶误差棒重叠、图例遮挡与总标题间距问题。

#### 2. 独立测试集（Test, N=832）核心实测数据（使用 Val 冻结平衡阈值）
- `Exp-1 SimpleCNN`（3 种子）：Test ROC-AUC `0.9921 ± 0.0011` | PR-AUC `0.9970` | Recall `95.06%` | Spec `95.70%` | F1 `96.68%` | 细菌 `96.4%` vs 病毒 `92.6%`
- `Exp-2 SimpleCNN+Aug+WCE`（3 种子）：Test ROC-AUC `0.9880 ± 0.0013` | PR-AUC `0.9953` | Recall `93.63%` | Spec `95.41%` | F1 `95.86%` | 细菌 `95.0%` vs 病毒 `91.1%`
- `Exp-3 ResNet18`（3 种子）：Test ROC-AUC `0.9942 ± 0.0004` | PR-AUC `0.9978` | Recall `96.43%` | Spec `97.04%` | F1 `97.63%` | 细菌 `97.3%` vs 病毒 `94.8%`
- `Exp-4 MobileNetV2`（3 种子）：Test ROC-AUC **`0.9951 ± 0.0009`** | PR-AUC **`0.9982`** | Recall `95.77%` | Spec `96.89%` | F1 `97.26%` | 细菌 `96.8%` vs 病毒 `93.9%`
- `Opt-A1`（仅增强 s42）：Test AUC `0.9888`；`Opt-A2`（仅加权 s42）：Test AUC `0.9915`（拆解确认数据增强是 SimpleCNN AUC 微降主因，WCE 仅略改变概率偏置）。
- **Grad-CAM 全量 Test 捷径定量证据（`fig_cam_roi_box.png`）**：`Exp-4 MobileNetV2` 四角 15% 边缘伪影区能量占比中位数显著最低（~2.9% vs `Exp-1` ~7.8% / 错误样本 10.4%），同时中央肺野能量占比中位数最高（~77.5%）。

#### 3. W3 任务 3.3–3.5（`w3-app-analysis` 分支，停在过目关 4）
- PR #10 Squash merge 入 `main`（`200e815`），关闭 Issue #4；切出 `w3-app-analysis`。
- `scripts/failure_gallery.py`：产出 `outputs/summary/failure_cases.csv`（Exp-4 Test 集全部 9 FP + 21 FN = 30 例，配并排原图/Grad-CAM JPEG）与 20 张 Grad-CAM 人工复核底稿 `outputs/figures/manual_review_20_gradcam.png`（5 TP / 5 TN / 5 FP / 5 FN，seed=2026，目检确认全部概率与标签一致）及空白打分表 `outputs/summary/manual_review_20.csv`。
- 完整 3-Tab Streamlit 应用（`src/pneumo/app/{texts.py, ui_components.py, streamlit_app.py}`）：
  - 修复过目关 2 暴露的 3 个 UI 问题：Matplotlib 水平概率柱状图+阈值竖线替代空白 `st.bar_chart`、`>99.9% / <0.1%` 替代 `100.0%`、精简指标标签；并全量替换为 `width="stretch"` 消除 Streamlit 1.68 弃用告警。
  - 侧边栏支持 4 个 Release 权重切换（默认 Exp-4 MobileNetV2）、3 档 Val 阈值按钮与滑块、Grad-CAM 开关/目标类/透明度滑块（拖动阈值与透明度均零 GPU 重算）。
  - Tab 1（单图辅助筛查：上传 + 8 例脱敏 Test 演示样例 + 盲测标签开关）、Tab 2（实时实验对比看板 + 联动阈值扫描图 + 30 例交互失败画廊 + 数据划分卡片）、Tab 3（关于与合规/局限披露）。
- **验证状态**：
  - G4 全量测试：`pytest -q` → **31 passed**（4.87s）
  - GPU 无头 `AppTest`：6/6 交互项通过（热态含 Grad-CAM `104.6 ms`，验证滑块零重算）
  - CPU-only 无头 `AppTest`（`CUDA_VISIBLE_DEVICES="-1"`）：6/6 交互项通过（冷态 `215.6 ms`，热态 `103.1 ms`）

#### 4. 过目关 4 完成与视觉升级（2026-12-20）
- **20 张 Grad-CAM 人工复核定稿**（`outputs/summary/manual_review_20.csv`，用户亲自评级并复核确认 `#17` 调为 `C`、补齐 20 条图注）：
  - 总计：**A = 3 (15%) · B = 12 (60%) · C = 5 (25%) · D = 0 (0%)**；
  - 预测正确组（TP+TN, N=10）：A+B = **100%**（C = **0%**）；
  - 预测错误组（FP+FN, N=10）：A+B = **50%**，C = **50%**（FN 漏诊组 C 高达 **4/5 = 80%**）；
  - 关键洞察：TN 组 5 张全评为 `B`（热力图覆盖纵隔/心影边界），揭示了自动化矩形 ROI 框无法区分肺实质与纵隔心影的指标局限。
- **黑曜石悬浮卡片 UI 升级**：新增 `.streamlit/config.toml` 与 `src/pneumo/app/styles.py`，重构暗色原生概率柱状图、语义分色 KPI/判定横幅/侧边栏规格卡与 Tab 2/3 悬浮卡片；G4 `pytest -q` **31 passed**，GPU/CPU 无头 `AppTest` 6/6 全通过。
- **下一步（进入 W4）**：合并 `w3-app-analysis` 至 `main`（关闭 Issue #5），切出 `w4-docs-release` 完成课程报告 PDF、演示视频脚本、G5 干净复现演练与 GitHub Release `v1.0`。

---

### [2026-12-20] Session 08 — W4 文档定稿、理工科报告 PDF（过目关 5 通过）、GitHub Release `v1.0` 与 G5 干净复现演练

#### 1. 交付产物与文档收尾
- PR #11 Squash merge 入 `main`（`f2a295e`），关闭 Issue #5，M3 全部达成；切出 `w4-docs-release`。
- 公开仓更新：`README.md`（完整指标表 + 零数据加载 Release 体验指南 + SHA256 表）、`docs/model_card.md`（Mitchell et al. 标准模型卡）、`docs/video_script.md`（4 分 15 秒实机录屏分镜脚本与压制参数）、`ui_components.py`（对齐 `split_stats.json` 键名）、`CHANGELOG.md` & `TASKS.md`。全仓隐私扫描确认个人敏感信息 0 命中。
- 课程项目报告 PDF（本地交付目录 `deliverables/Pneumonia-Aid_课程项目报告.pdf`，未入公开仓）：Typst 0.15 编译生成 **10 页（正文 8 页 + 附录 A–D 2 页，0 孤行溢页，4.32 MB）**，全部 10 页逐页导出 PNG 目检通过，获过目关 5 确认。

#### 2. Release `v1.0` 发布与 G5 干净克隆复现
- 合并 `w4-docs-release` 至 `main`（关闭最后一个 Issue #6），打 tag `v1.0` 并发布 GitHub Release `v1.0`（附 4 个代表性模型权重共 `54.41 MB`、`release_weights_manifest.json` 及 `SHA256SUMS.txt`）。
- 执行 G5 干净目录克隆复现演练（从线上克隆仓库 + 在线下载 Release `v1.0` 权重 + SHA256 核验 + `pytest` 快速门禁 + 纯 CPU 无头 `AppTest` 端到端验证）。
- **剩余收官动作（由用户完成）**：按 `docs/video_script.md` 录制 3–5 分钟演示视频 MP4（≤ 85 MB），于 2027-01-11 截止前在微信小程序「课程大作业」上传 `.pdf` + `.mp4` 两附件。

---

### [2026-12-26] Session 09 — Codex (`gpt-6.3-astra high`) + Antigravity 联合后端审查与 `v1.0.1` 安全加固

#### 1. 联合审查与冻结边界界定
- 通过 `codex-mcp` 委托 `gpt-6.3-astra`（`effort="high"`）对全部 25 个后端及衔接核心文件做深度静态审查，并与本地并行自查结果逐项交叉核实，共定位 **1 P0 / 8 P1 / 10 P2 / 5 P3**。
- 严格区分冻结影响：全部 **19 项 `Safe` 缺陷**立即在分支 `fix/v1.0.1-backend-hardening` 实施加固（零改动 4 个 Release 权重、`splits_v1.csv` 与已发布 Test 汇总表）；其余 **5 项 `Frozen-Impact` 项**（BF16/FP32 精度统一、阈值先量化再验证、全精度代表权重选择、患者级聚类 Bootstrap、PNG 患者键正则）登记于 `docs/design-decisions.md` D-17 留待下一独立实验版本。

#### 2. 落地加固清单与回归验证
- 封存测试防重跑覆盖锁（`final_test_eval.py`）、Val 评估默认只读权重（`evaluate.py`）、人工复核防清空（`failure_gallery.py`）；
- 独立 CPU 回退 `ModelBundle` 副本 + `RLock` 并发保护 + `torch.autograd.grad` 无参梯度 Grad-CAM + 概率/CAM 拆离缓存（修复滑块翻类热图错配）+ 4 位精确冻结阈值保真；
- `ChestXrayDataset` / `predict_split` 强制三方 SHA1 校验 + 像素预算解压炸弹拦截 + 统一 EXIF/16 位/RGBA 显示图 + NaN/Inf 阻断 + HTML 转义 + 原子落盘与循环 YAML 检测；
- 新增 `tests/test_backend_hardening.py`（18 项零数据回归测试），并在 PR #13 接受 Codex 二次复审后全数闭环 6 项阻塞项（B1–B6：强制重评指标隔离、冻结汇总保护与 Test 优先去重、空 SHA1 拒放行、官方 Exp-2 精确 filename 映射、人工评级/备注零覆写、CAM 二次回退不丢分类结果）；全量 `pytest -q` **`49 passed`**（6.15s），GPU/CPU 双模式无头 `AppTest` 7/7 全通过（CPU 热态总耗时降至 `84.0 ms`）。
