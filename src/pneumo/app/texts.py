"""Centralized Chinese UI copy and compliance notices for Streamlit app (§5.2)."""

APP_TITLE = "Pneumonia-Aid：胸部 X 光肺炎辅助筛查系统（教学演示）"

TOP_DISCLAIMER = (
    "⚠ 教学免责声明：本系统基于公开匿名儿科胸片数据集（Kermany et al., Cell 2018, CC BY 4.0）构建，"
    "仅用于《人工智能导论》课程教学演示，不构成任何临床医疗诊断依据。请勿上传含个人隐私的真实医院病历影像。"
)

MODE_INFO = {
    "high_sensitivity": {
        "badge": "🟠 高敏感防漏诊模式",
        "desc": "阈值较低，尽量不漏掉疑似肺炎病例，但正常胸片被误报的概率上升。",
    },
    "balanced": {
        "badge": "🟢 平衡模式",
        "desc": "在验证集上使敏感度与特异度之和（Youden J）最大的推荐阈值。",
    },
    "high_specificity": {
        "badge": "🔵 高特异度模式",
        "desc": "阈值较高，优先减少正常胸片误报，但轻度肺炎漏诊风险上升。",
    },
}

VERDICT_TEXT = {
    "PNEUMONIA": "🔴 疑似肺炎（PNEUMONIA，模型判断）",
    "NORMAL": "🟢 未见明显肺炎征象（NORMAL，模型判断）",
}
