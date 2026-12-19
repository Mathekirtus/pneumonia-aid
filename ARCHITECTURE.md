# Pneumonia-Aid 系统架构说明

> **版本**：W3 完整系统版（2026-12-19）—— 已完成封存 Test 评估、全套实验图表、失败案例画廊与完整 3-Tab Streamlit 交互应用。

## 1. 分层架构与依赖原则

```mermaid
flowchart LR
    A["Kaggle 原始数据<br/>raw/chest_xray/{train,val,test}"] --> B["scripts/check_raw.py + eda.py<br/>完整性校验 + EDA"]
    B --> C["pneumo.data.{parse, build_splits}<br/>sha1 去重 + patient_key 分组"]
    C --> D[("data/splits/splits_v1.csv<br/>冻结 + SPLITS_SHA1.txt")]
    D --> E["pneumo.data.{transforms, cache, dataset}<br/>256x256 uint8 内存缓存 (.npz)"]
    E --> F["pneumo.models + pneumo.training<br/>YAML 配置 + bf16 + SequentialLR"]
    F --> G[("outputs/runs & release_weights<br/>best.pt (weights_only=True)")]
    G --> H["pneumo.evaluation + scripts/final_test_eval.py<br/>Val 3 档阈值 + 唯一一次 Test 评估"]
    G --> K["pneumo.explain.{gradcam, overlay}<br/>fp32 Grad-CAM + ROI/四角伪影定量"]
    G --> I["pneumo.inference<br/>输入校验 + D-16 统一预处理 + predict/decide"]
    K --> I
    I --> J["Streamlit 3-Tab Web App<br/>单图筛查 · 实验对比看板 · 合规说明"]
    H --> J
```

**单向依赖约束**：`data → models → training → evaluation / explain → inference → app`。前端 `app` 仅调用 `pneumo.inference`、`pneumo.explain.overlay.overlay_cam`（纯 CPU 重混合缓存热力图）以及读取 `outputs/summary`、`outputs/figures`、`demo_samples`，不直接依赖训练模块。

## 2. 核心模块职责

| 模块 | 职责边界 | 关键契约与保护机制 |
| :--- | :--- | :--- |
| `pneumo.data` | 病人编号解析、SHA1 全局去重、分层分组划分、16 位安全读图标准化、256px 内存缓存与 Dataset | `splits_v1.csv` 冻结 SHA1；`load_and_standardize` 为缓存与推理共用唯一入口（D-14/D-16） |
| `pneumo.models` | 统一构建 `SimpleCNN`（0.39M）、`ResNet18`（11.2M）、`MobileNetV2`（2.2M），暴露 Grad-CAM 层与差分学习率分组 | 统一 `[B, 3, 224, 224] → [B, 2]` 输出头 |
| `pneumo.training` | 可复现种子、AdamW + `SequentialLR`（warmup+cosine）、bf16 AMP、早停、原生类型安全 Checkpoint | `torch.load(..., weights_only=True)` 严格通过，禁止 numpy 标量入 meta |
| `pneumo.evaluation` | Sensitivity/Specificity/ROC-AUC/PR-AUC、仅 Val 确定 3 档阈值并回写 Checkpoint、延迟基准与汇总表 | 开发期严禁加载 Test；Test 评估锁死至 `v0.9-exp-freeze` 并仅执行一次 |
| `pneumo.explain` | 自实现 fp32 Grad-CAM（tensor hook 防 inplace ReLU 冲突）、jet 叠加、`cam_roi_ratio` 与 `cam_corner_ratio` | 零梯度防 NaN；全量 Test（N=832）三架构空间能量定量审计 |
| `pneumo.inference` | 20 MB / 128 px / 损坏图阻断校验、彩色与宽高比非阻断警告、缓存推理、GPU 异常自动 CPU 回退与纯函数 `decide()` | 拖动阈值滑块与透明度滑块零 GPU 重算；推理与评估张量逐像素相等 |
| `pneumo.app` | 完整 3-Tab Streamlit 界面（单图筛查+8 例脱敏演示样例+Grad-CAM 透明度、实时实验看板+30 例失败画廊、合规与局限页） | Matplotlib 水平概率条+阈值线；`>99.9% / <0.1%` 防过度自信格式；GPU/CPU 无头验证通过 |
