"""Centralized Chinese UI copy, formatting helpers, and compliance notices for Streamlit app (§5.2)."""

from __future__ import annotations

APP_TITLE = "Pneumonia-Aid：胸部 X 光肺炎辅助筛查与可解释可视化系统"
APP_SUBTITLE = "《人工智能导论（理工）》课程项目 · 患者级防泄漏划分 · 4 架构受控对比 · 自实现 Grad-CAM"

TOP_DISCLAIMER = (
    "⚠ 教学免责声明：本系统基于公开匿名儿科胸片数据集（Kermany et al., Cell 2018, CC BY 4.0）构建，"
    "仅用于《人工智能导论》课程教学演示，不构成任何临床医疗诊断依据。请勿上传含个人隐私的真实医院病历影像。"
)

SIDEBAR_LICENSE_NOTE = (
    "**数据许可**：Kermany et al., *Cell* 2018（CC BY 4.0）\n\n"
    "**仓库**：[Mathekirtus/pneumonia-aid](https://github.com/Mathekirtus/pneumonia-aid)\n\n"
    "仅作教学与模型可解释性演示，禁止用于真实临床诊疗决策。"
)

MODE_INFO = {
    "high_sensitivity": {
        "badge": "🟠 高敏感防漏诊模式",
        "desc": "阈值较低，尽量减少肺炎漏诊（FN），适合初筛；代价是正常胸片误报（FP）比例上升。",
    },
    "balanced": {
        "badge": "🟢 平衡模式（Youden J 最优）",
        "desc": "在验证集上使敏感度与特异度之和（Recall + Specificity）最大的推荐操作点。",
    },
    "high_specificity": {
        "badge": "🔵 高特异度模式",
        "desc": "阈值较高，优先减少正常胸片误报（FP）；代价是轻度/病毒性肺炎漏诊风险上升。",
    },
}

VERDICT_TEXT = {
    "PNEUMONIA": "🔴 疑似肺炎（PNEUMONIA，模型判断）",
    "NORMAL": "🟢 未见明显肺炎征象（NORMAL，模型判断）",
}

DEMO_CATEGORY_CN = {
    "typical_normal": "典型正常",
    "typical_pneumonia_bacteria": "典型细菌性肺炎",
    "typical_pneumonia_virus": "典型病毒性肺炎",
    "borderline": "近阈值边界样例",
    "false_negative": "典型漏诊挑战样例",
    "false_positive": "典型误报挑战样例",
}

REPO_URL = "https://github.com/Mathekirtus/pneumonia-aid"


def format_prob(prob: float) -> str:
    """Format probability without misleading clinical '100.0%' or '0.0%' certainty (Gate-2 fix)."""
    p = float(prob)
    if p >= 0.9995:
        return ">99.9%"
    if p <= 0.0005:
        return "<0.1%"
    return f"{p * 100:.1f}%"


def interpret_cam_roi(roi_ratio: float | None, cam_empty: bool = False) -> str:
    """Return concise Chinese interpretation of Grad-CAM central lung-field energy ratio."""
    if cam_empty or roi_ratio is None:
        return "当前解释目标未产生正向激活（例如模型对正常胸片给出极低肺炎概率），可切换「热力图解释目标」为「模型当前预测类」查看支持依据。"
    pct = roi_ratio * 100.0
    if roi_ratio >= 0.65:
        return f"中央肺野能量占比 **{pct:.1f}%**（≥65%）：热力图主要聚焦于胸廓/肺野核心解剖区域，较少受边框伪影干扰。"
    if roi_ratio >= 0.45:
        return f"中央肺野能量占比 **{pct:.1f}%**（45%–65%）：部分关注肺野，但存在一定比例偏移至纵隔、膈肌或边缘区域，建议结合原图复核。"
    return f"中央肺野能量占比 **{pct:.1f}%**（<45%）：热力图明显偏离肺野中心，可能受图像边框、R/L 文本标记或电极片等捷径伪影干扰，预测可靠性需谨慎看待。"
