# 模块间接口契约（Interfaces Specification）

> **版本**：`v1.0`（2026-12-15 冻结基准）  
> **变更规则**：v1.0 冻结后任何字段增删或签名破坏性变更，必须同步：① 在 `docs/design-decisions.md` 记录原因；② 版本号 +0.1；③ 更新对应 `tests/` 断言。  
> **分层依赖约束**：`data → models → training → evaluation / explain → inference → app`，只允许上层依赖下层；`app` 只能调用 `inference` 与读取 `outputs/summary`、`outputs/figures`、`demo_samples`。

---

## 1. 数据划分索引：`data/splits/splits_v1.csv`

| 列名 | 类型 | 示例 | 约束说明 |
| :--- | :--- | :--- | :--- |
| `image_id` | `str` | `PNEU_person1000_bacteria_2931` | 全局唯一，`{NORMAL\|PNEU}_{stem}`；重名追加 `_{orig_split}` |
| `rel_path` | `str` | `train/PNEUMONIA/person1000_bacteria_2931.jpeg` | 相对 `DATA_ROOT/raw/chest_xray`，统一使用 `/` |
| `patient_key` | `str` | `P:person1000` / `N:IM-0115` / `N2:IM-0927` | 带命名空间的病人分组键；未匹配记 `U:{filename}` |
| `key_parsed` | `bool` | `True` | 文件名正则是否成功解析 |
| `label` | `str` | `PNEUMONIA` | 严格 ∈ `{NORMAL, PNEUMONIA}` |
| `label_idx` | `int` | `1` | `NORMAL=0`，**`PNEUMONIA=1`（阳性类）** |
| `subtype` | `str` | `bacteria` | ∈ `{normal, bacteria, virus, unknown}` |
| `orig_split` | `str` | `train` | 原 Kaggle 目录 ∈ `{train, val, test}` |
| `split` | `str` | `val` | 新划分 ∈ `{train, val, test}` |
| `width` | `int` | `1858` | 原始像素宽度 |
| `height` | `int` | `1600` | 原始像素高度 |
| `mode` | `str` | `L` | PIL 原始模式（`L` / `RGB` / …） |
| `sha1` | `str` | 40 位小写十六进制 | 原始文件字节 SHA1，**去重后全局唯一** |

**配套冻结文件**：
- `data/splits/SPLITS_SHA1.txt`：整份 `splits_v1.csv` 的 SHA1（保护清单，`tests/test_data.py` 强制校验）。
- `data/splits/duplicates_removed.csv`：列 `rel_path, kept_rel_path, sha1, reason`，记录精确去重与冲突标签剔除明细。
- `data/splits/split_stats.json`：记录划分种子、各集合图像数、病人数、阳性率与亚型分布。

---

## 2. 图像标准化与预处理一致性契约（D-14 / D-16）

```python
def load_and_standardize(src: str | Path | bytes | PIL.Image.Image) -> tuple[PIL.Image.Image, dict]:
    """
    缓存生成 (pneumo.data.cache) 与单图推理 (pneumo.inference.api) 共用的唯一读图标准化入口。
    步骤：
      1. PIL 打开并执行 exif_transpose；记录原始 orig_size, orig_mode, aspect_ratio。
      2. 位深统一：
         - mode in {"I;16", "I;16B", "I", "F"}：转 np.float32；若 max == min 抛 InvalidImageError，
           否则 min-max 线性归一到 [0, 255] 转 uint8，再 Image.fromarray(..., mode="L")。
           （严禁直接 .convert("L")）
         - mode in {"RGBA", "LA"}：合成到黑色背景后转 "L"。
         - mode == "P"：先转 "RGB" 再转 "L"。
         - 其他：转 "L"。
      3. 双线性缩放至 256×256（不保持宽高比，不使用 CenterCrop）。
    返回：(PIL.Image(mode="L", size=(256, 256)), info_dict)
    """
```

- **评估与推理变换**：`build_transforms(train=False)` 接收 `256×256` 灰度图 → `Resize((224, 224), BILINEAR)` → 复制为 3 通道 → `ToTensor()` → ImageNet `mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]` 标准化。
- **锁定断言**：`tests/test_inference_api.py` 断言同一 Test 图像经推理链路与经 `cache_256_v1.npz` 评估链路得到的 `[3, 224, 224]` 张量逐像素相等。

---

## 3. Checkpoint 契约：`best.pt`（PyTorch ≥ 2.6 `weights_only=True` 兼容）

```python
{
    "format_version": "1.0",
    "model_name": "resnet18",                 # "simple_cnn" | "resnet18" | "mobilenet_v2"
    "arch_kwargs": {"num_classes": 2, "dropout": 0.2},
    "state_dict": model.state_dict(),
    "class_names": ["NORMAL", "PNEUMONIA"],
    "positive_index": 1,
    "input_size": [224, 224],
    "in_channels": 3,
    "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    "preprocess": "load_and_standardize(exif, 16bit->minmax uint8, L, resize256) -> eval: resize224 -> 3ch -> normalize",
    "gradcam_layer": "layer4",                # 由 get_gradcam_layer 解析
    "thresholds": {                           # 全部仅在 Val 上确定（D-09）
        "balanced": 0.50,                     # float，Youden J 最大
        "high_sensitivity": 0.20,             # float，Val Recall >= 0.95 下 Spec 最大
        "high_specificity": 0.80,             # float，Val Spec >= 0.90 下 Recall 最大
        "constraint_met": {
            "high_sensitivity": True,
            "high_specificity": True,
        },
    },
    "best_val": {"epoch": 1, "roc_auc": 0.0, "pr_auc": 0.0, "loss": 0.0},
    "train_config": {},                       # 展开后的纯原生 Python dict
    "seed": 42,
    "split_file_sha1": "",                    # 对应 data/splits/SPLITS_SHA1.txt
    "git_commit": "unknown",
    "torch_version": "2.11.0+cu128",
    "created_at": "2026-12-15T00:00:00+08:00",
}
```

> **强约束**：除 `state_dict` 外，所有字段值必须是**原生 Python 类型**（`dict / list / str / int / float / bool / None`），严禁存入 NumPy 标量或自定义对象；加载统一使用 `torch.load(path, map_location=device, weights_only=True)`。

---

## 4. 前后端推理契约：`pneumo.inference`

```python
@dataclass(frozen=True)
class ModelBundle:
    model: torch.nn.Module          # 已 eval()、已在 device 上
    meta: dict                      # Checkpoint 去掉 state_dict 后的全部元信息
    device: torch.device
    gradcam_layer: torch.nn.Module

class InvalidImageError(ValueError):
    """输入不是合法图像或触发阻断校验；message 为可直接面向用户展示的中文提示。"""

def load_bundle(ckpt_path: str | Path, device: str = "auto") -> ModelBundle: ...

def decide(prob_pneumonia: float, threshold: float, meta: dict) -> dict:
    """仅基于已算概率与阈值重算判定结论与模式（拖动阈值滑块时不重复推理）。
    返回: {"threshold": float, "pred_label": str, "mode": str}
    """

def predict(
    image: PIL.Image.Image | bytes,
    bundle: ModelBundle,
    threshold: float | None = None,          # None -> 使用 meta["thresholds"]["balanced"]
    with_cam: bool = True,
    cam_target: Literal["pneumonia", "pred"] = "pneumonia",
) -> dict: ...
```

### `PredictionResult` 返回字典字段

| 键 | 类型 | 说明 |
| :--- | :--- | :--- |
| `model_name` | `str` | 来自 `meta["model_name"]` |
| `prob_pneumonia` | `float` | softmax 第 1 维，∈ `[0, 1]` |
| `probs` | `dict[str, float]` | `{"NORMAL": p0, "PNEUMONIA": p1}`，和为 `1.0` |
| `threshold` | `float` | 实际使用的判定阈值 |
| `pred_label` | `str` | `prob_pneumonia >= threshold` → `"PNEUMONIA"`，否则 `"NORMAL"` |
| `mode` | `str` | `"high_sensitivity"` / `"balanced"` / `"high_specificity"` |
| `cam` | `np.ndarray \| None` | `float32 [224, 224]` ∈ `[0, 1]` |
| `overlay` | `np.ndarray \| None` | `uint8 [H, W, 3]`，原图分辨率叠加 |
| `cam_roi_ratio` | `float \| None` | CAM 能量落在中央肺野参考框内的比例 |
| `latency_ms` | `dict[str, float]` | `{"preprocess", "inference", "gradcam", "total"}`（GPU 前后同步） |
| `device` | `str` | `"cuda"` / `"cpu"` |
| `input_info` | `dict` | `{"orig_size": (W, H), "orig_mode": str, "aspect_ratio": float}` |
| `warnings` | `list[str]` | 非阻断性中文提示（彩色图、极端宽高比、模式转换、儿科域外提醒） |
