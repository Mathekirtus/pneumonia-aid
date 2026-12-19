# 报告与看板图表资产对照表（Report Assets Map）

> 本表确保课程报告与 Streamlit 看板中的每一张图表均可由单条命令从 `outputs/` 自动复现，杜绝手工拼图（plan v1.1 §0.2 & §4.4.3）。

| 图表文件 | 生成命令 | 报告章节 | 看板位置 |
| :--- | :--- | :---: | :---: |
| `outputs/figures/eda_class_distribution.png` | `python scripts/eda.py` | §3 数据集 | — |
| `outputs/figures/eda_resolution.png` | `python scripts/eda.py` | §3 / §6 捷径分析 | — |
| `outputs/figures/eda_images_per_patient.png` | `python scripts/eda.py` | §3 防泄漏依据 | — |
| `outputs/figures/eda_samples_grid.png` | `python scripts/eda.py` | §3 数据样例 | — |
| `outputs/figures/eda_split_stats.png` | `python scripts/eda.py` | §3 划分均衡性 | Tab2 数据卡片 |
| `outputs/figures/fig_curves_all.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 收敛曲线 | Tab2 看板 |
| `outputs/figures/fig_compare_bar.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 主对比图 | Tab2 看板 |
| `outputs/figures/fig_confusion_grid.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 混淆矩阵 | Tab2 看板 |
| `outputs/figures/fig_roc_pr.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 ROC / PR | Tab2 看板 |
| `outputs/figures/fig_threshold_sweep_{exp1..exp4}.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 阈值扫描 | Tab2 看板（随模型联动） |
| `outputs/figures/fig_speed_vs_auc.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 部署权衡 | Tab2 看板 |
| `outputs/figures/fig_subtype_recall.png` | `python scripts/make_figures.py --summary outputs/summary` | §6 亚型分析 | Tab2 看板 |
| `outputs/figures/fig_gradcam_gallery.png` | `python scripts/make_figures.py --summary outputs/summary` | §6 可解释性 | Tab2 看板 |
| `outputs/figures/fig_cam_roi_box.png` | `python scripts/make_figures.py --summary outputs/summary` | §6 捷径定量 | Tab2 看板 |
| `outputs/figures/manual_review_20_gradcam.png` | `python scripts/failure_gallery.py` | §6 人工复核 | Tab2 失败画廊 |
