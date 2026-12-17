# Pneumonia-Aid 系统架构说明（W2 MVP 初稿）

> **版本**：v0.1-mvp（2026-12-17）—— W4 将随完整 UI 与实验看板定稿。

## 1. 分层架构与依赖原则

```mermaid
flowchart LR
    A["Kaggle 原始数据<br/>raw/chest_xray/{train,val,test}"] --> B["scripts/check_raw.py + eda.py<br/>完整性校验 + EDA"]
    B --> C["pneumo.data.{parse, build_splits}<br/>sha1 去重 + patient_key 分组"]
    C --> D[("data/splits/splits_v1.csv<br/>冻结 + SPLITS_SHA1.txt")]
    D --> E["pneumo.data.{transforms, cache, dataset}<br/>256x256 uint8 内存缓存 (.npz)"]
    E --> F["pneumo.models + pneumo.training<br/>YAML 配置 + bf16 + SequentialLR"]
    F --> G[("outputs/runs/{run_id}/<br/>best.pt (weights_only=True) + history.csv")]
    G --> H["pneumo.evaluation<br/>Val 3 档阈值 + 指标汇总"]
    G --> I["pneumo.inference<br/>输入校验 + D-16 统一预处理 + predict/decide"]
    I --> J["Streamlit Web App<br/>单图筛查 + 阈值实时联动"]
```

**单向依赖约束**：`data → models → training → evaluation / explain → inference → app`。前端 `app` 仅调用 `pneumo.inference` 与读取 `outputs/summary`、`outputs/figures`，不直接依赖训练模块。

## 2. 核心模块职责

| 模块 | 职责边界 | 关键契约与保护机制 |
| :--- | :--- | :--- |
| `pneumo.data` | 病人编号解析、SHA1 全局去重、分层分组划分、16 位安全读图标准化、256px 内存缓存与 Dataset | `splits_v1.csv` 冻结 SHA1；`load_and_standardize` 为缓存与推理共用唯一入口（D-14/D-16） |
| `pneumo.models` | 统一构建 `SimpleCNN`（0.39M）、`ResNet18`（11.2M）、`MobileNetV2`（2.2M），暴露 Grad-CAM 层与差分学习率分组 | 统一 `[B, 3, 224, 224] → [B, 2]` 输出头 |
| `pneumo.training` | 可复现种子、AdamW + `SequentialLR`（warmup+cosine）、bf16 AMP、早停、原生类型安全 Checkpoint | `torch.load(..., weights_only=True)` 严格通过，禁止 numpy 标量入 meta |
| `pneumo.evaluation` | Sensitivity/Specificity/ROC-AUC/PR-AUC、仅 Val 确定 3 档阈值并回写 Checkpoint、汇总表生成 | 开发期严禁加载 Test；Test 评估锁死至 `v0.9-exp-freeze` |
| `pneumo.inference` | 20 MB / 128 px / 损坏图阻断校验、彩色与宽高比非阻断警告、缓存推理与纯函数 `decide()` | 拖动阈值滑块零 GPU 重算；推理与评估张量逐像素相等 |
| `pneumo.app` | Streamlit 交互界面、模型权重缓存与会话级推理缓存、顶部常驻教学免责横幅 | W2 实现端到端上传真推理 MVP；W3 升级模型切换、Grad-CAM 与实验看板 |
