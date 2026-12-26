# Pneumonia-Aid：基于深度学习的胸部 X 光肺炎辅助筛查与可解释可视化系统

> **教学免责声明**：本系统基于公开匿名儿科胸片数据集（Kermany et al., *Cell* 2018，CC BY 4.0）构建，仅用于《人工智能导论（理工）》课程教学演示，**不构成任何临床医疗诊断依据**。严禁上传或公开任何真实个人病历及含隐私水印影像。

---

## 项目亮点

- **患者级防泄漏划分（`data-v1`）**：合并原始目录后按 SHA1 全局去重（剔除 32 张精确重复图），再按命名空间患者编号 `patient_key` 执行 `StratifiedGroupKFold` 分组划分（`Train 4,159 / Val 833 / Test 832`，共 3,117 位患者），根除原 Kaggle 划分中 **170 位跨集患者泄漏**，并冻结 `splits_v1.csv` 的 SHA1。
- **14 次受控对比实验与封存测试纪律（`v0.9-exp-freeze`）**：固定划分与 `256×256` 内存缓存 `bf16` 训练流水线，完成 **4 组主实验 × 3 随机种子 + 2 组消融**。所有 3 档判定阈值（高敏感 / 平衡 / 高特异）仅在验证集确定，封存测试集仅在实验冻结后一次性评估。
- **自实现 Grad-CAM 与捷径定量审计**：手写 fp32 Grad-CAM（防 inplace ReLU 冲突与零梯度 NaN），对全量 832 张测试图计算中央肺野聚焦度（ROI）与四角 15% 边缘伪影能量占比，并结合 20 张人工盲审复核定量印证迁移学习对采集伪影的抑制作用。
- **黑曜石悬浮风 3-Tab Streamlit 交互系统**：集成 4 模型一键切换、8 例脱敏 Test 演示样例（支持盲测标签开关）、阈值与 Grad-CAM 透明度**零 GPU 重算**实时联动、实时实验对比看板与 30 例交互失败画廊，支持 GPU 异常自动回退 CPU。

---

## 独立测试集核心结果（Test, N = 832，3 随机种子 mean ± std）

| 实验组 | 模型架构 | 增强/加权 | Test ROC-AUC | Test PR-AUC | Test Recall | Test Spec | Test F1 | 细菌 vs 病毒 Recall | 参数 / 体积 | GPU / CPU 延迟 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp-1** | `SimpleCNN`（从零训练） | 否 / 否 | `0.9921 ± 0.0011` | `0.9970` | `95.06%` | `95.70%` | `96.68%` | `96.4% / 92.7%` | 0.39M / 1.5 MB | `0.50 / 5.84 ms` |
| **Exp-2** | `SimpleCNN`（增强+加权） | 是 / 是 | `0.9880 ± 0.0013` | `0.9953` | `93.63%` | `95.41%` | `95.86%` | `95.0% / 91.1%` | 0.39M / 1.5 MB | `0.50 / 5.84 ms` |
| **Exp-3** | `ResNet18`（ImageNet 微调） | 是 / 是 | `0.9942 ± 0.0004` | `0.9978` | **`96.43%`** | **`97.04%`** | **`97.63%`** | **`97.3% / 94.8%`** | 11.18M / 42.7 MB | `2.06 / 11.69 ms` |
| **Exp-4** | **`MobileNetV2`（推荐）** | 是 / 是 | **`0.9951 ± 0.0009`** | **`0.9982`** | `95.77%` | `96.89%` | `97.26%` | `96.8% / 93.9%` | **2.23M / 8.7 MB** | `3.69` / **`7.96 ms`** |
| Opt-A1 | `SimpleCNN`（仅增强消融） | 是 / 否 | `0.9888` | `0.9956` | `92.92%` | `96.44%` | `95.67%` | `94.2% / 90.6%` | 0.39M / 1.5 MB | `0.54 / 6.04 ms` |
| Opt-A2 | `SimpleCNN`（仅加权消融） | 否 / 是 | `0.9915` | `0.9968` | `97.53%` | `92.44%` | `97.37%` | `98.5% / 95.8%` | 0.39M / 1.5 MB | `0.54 / 6.04 ms` |

- **Grad-CAM 全量 Test 空间定量（N = 832）**：`Exp-4 MobileNetV2` 中央肺野能量中位数 **`77.5%`**、四角 15% 伪影中位数仅 **`2.8%`**；相比之下从零训练的 `Exp-1 SimpleCNN` 四角伪影中位数达 `7.9%`（错误样本高达 **`10.4%`**）。
- **20 张 Test Grad-CAM 人工复核**：预测正确组（TP+TN, N=10）边缘伪影率 **`0%`**，预测错误组（FP+FN, N=10）伪影率 **`50%`**（FN 漏诊组达 **`80%`**）。

---

## 快速体验（无需重新训练，直接加载 Release `v1.0` 权重）

### 1. 克隆仓库并安装依赖
```powershell
git clone https://github.com/Mathekirtus/pneumonia-aid.git
cd pneumonia-aid
python -m pip install -e .
```
> 推荐环境：Python 3.11 + PyTorch 2.x（GPU 或纯 CPU 均可运行；无 GPU 时自动回退 CPU，热态含 Grad-CAM 约 `86 ms/张`）。

### 2. 下载 4 个预训练 Release 权重（合计 54.41 MB）
从 [GitHub Release v1.0](https://github.com/Mathekirtus/pneumonia-aid/releases/tag/v1.0) 下载以下 4 个 `.pt` 权重放入 `outputs/release_weights/`（全部按最高 Val ROC-AUC 选出，兼容 `torch.load(..., weights_only=True)`）：

| 文件名 | 对应实验组 | 选中种子 | Val AUC | Test AUC | 体积 | SHA256 前 12 位 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `exp4_mobilenet_v2.pt` | Exp-4 MobileNetV2（默认推荐） | 42 | `0.9952` | `0.9940` | 8.70 MB | `a6d62840f9d9` |
| `exp3_resnet18.pt` | Exp-3 ResNet18 | 2026 | `0.9957` | `0.9939` | 42.71 MB | `bccc7e854302` |
| `exp2_cnn_aug_wce.pt` | Exp-2 SimpleCNN+Aug+WCE | 2026 | `0.9867` | `0.9892` | 1.50 MB | `f140ae757df3` |
| `exp1_simple_cnn.pt` | Exp-1 SimpleCNN 基线 | 7 | `0.9879` | `0.9909` | 1.50 MB | `e6009777451a` |

### 3. 启动交互式网页（内置 8 张脱敏 Test 样例，开箱即用）
```powershell
streamlit run src/pneumo/app/streamlit_app.py
```
- 强制验证纯 CPU 回退模式（PowerShell）：
```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
streamlit run src/pneumo/app/streamlit_app.py
```

---

## 从零完整复现实验（可选，需下载 Kaggle 数据集）

```powershell
# 1. 配置本机数据路径（指向 Kaggle chest-xray-pneumonia 解压目录）
Copy-Item configs\paths.example.yaml configs\paths.yaml
# 编辑 configs\paths.yaml 中的 data_root

# 2. 校验原始图像、生成 256x256 内存缓存并跑自动化测试
python scripts/check_raw.py
python -m pneumo.data.cache --config configs/data.yaml
pytest -q                                          # 52 项全量门禁（或加 -m "not gpu and not data and not slow" 跑快速门禁）

# 3. 批量运行全部 14 次受控训练（RTX 5070 Laptop 约 47 分钟）
pwsh scripts/run_all_experiments.ps1

# 4. 封存测试集复核、全套图表、失败画廊与 8 张脱敏样例
# 注：仓库已含冻结审计 outputs/summary/test_eval_audit.json，默认拒跑防覆盖；
# 传 --force 仅把独立复核结果隔离写入 outputs/summary_rerun_<时间戳>_<id>/，不改动冻结 outputs/summary/ 与 release_weights/
python scripts/final_test_eval.py --all-runs --force
python scripts/make_figures.py --summary outputs/summary   # 基于冻结汇总与 manifest 重绘全部 12 张图
python scripts/export_demo_samples.py
python scripts/failure_gallery.py                        # 自动保留已完成的人工复核评级 CSV
```

---

## 仓库目录导航

- `src/pneumo/`：核心模块化源码（`data` / `models` / `training` / `evaluation` / `explain` / `inference` / `app`）
- `configs/`：数据与 4 组主实验 + 2 组消融 YAML 配置及路径模板
- `data/splits/`：冻结的患者级划分清单 `splits_v1.csv`、`SPLITS_SHA1.txt` 与统计快照 `split_stats.json`
- `demo_samples/`：8 张匿名 Test 演示样本及清单（支持前端无原数据集直接体验）
- `outputs/summary/`：14 次实验汇总表、全量 Test Grad-CAM ROI 统计、30 例失败案例表与 20 图人工复核定稿表
- `outputs/figures/`：全部 18 张 EDA/实验/Grad-CAM 出版级图表与 30 例失败案例并排对比图
- `scripts/`：环境自检、数据校验、EDA、批量实验、一次性 Test 评估、自动出图与失败画廊脚本
- `tests/`：5 个核心 `pytest` 门禁套件（52 项单元测试与集成测试，含并发安全、防覆盖、三方 SHA1 强制校验、官方权重映射与 EXIF/16 位回归测试）
- `docs/`：需求文档、接口契约 `interfaces.md`、架构说明 `ARCHITECTURE.md`、模型卡 `model_card.md`、图表资产对照 `report_assets.md`、技术决策留痕 `design-decisions.md` 与推进日志 `PROGRESS_LOG.md`

---

## 许可与引用

- 本仓库源代码采用 [MIT License](LICENSE)。
- 数据集原始来源：Kermany, D. S., et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*. *Cell*, 172(5), 1122–1131（**CC BY 4.0**）。
