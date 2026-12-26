"""Obsidian floating-island visual design system with semantic typography hierarchy."""

from __future__ import annotations

import html
import streamlit as st

OBSIDIAN_CSS = """
<style>
/* ===== Global Obsidian Canvas & Semantic Palette ===== */
:root {
    --bg-canvas: #0d1017;
    --bg-surface: #141824;
    --bg-surface-2: #191f2e;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(129, 140, 248, 0.36);

    /* 4-tier text hierarchy */
    --text-bright: #f1f5f9;
    --text-body: #9aa7bd;
    --text-muted: #6c7a93;

    /* Semantic accent tokens */
    --c-indigo: #a5b4fc;
    --c-sky: #7dd3fc;
    --c-teal: #5eead4;
    --c-rose: #fda4af;
    --c-amber: #fcd34d;
    --c-violet: #c4b5fd;
}

.stApp {
    background: radial-gradient(1200px 600px at 82% -10%, rgba(99, 102, 241, 0.11), transparent 60%),
                radial-gradient(900px 500px at 12% 105%, rgba(45, 212, 191, 0.06), transparent 55%),
                var(--bg-canvas);
    color: var(--text-body);
}

.block-container {
    padding-top: 1.35rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1360px !important;
}

header[data-testid="stHeader"] {
    background: rgba(13, 16, 23, 0.72) !important;
    backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}

/* Calm body / caption / label colors so accents pop */
.stApp p, .stApp li {
    color: var(--text-body);
}
.stApp strong {
    color: #dbeafe;
}
.stApp code {
    color: var(--c-sky) !important;
    background: rgba(125, 211, 252, 0.09) !important;
    border: 1px solid rgba(125, 211, 252, 0.16);
    border-radius: 6px;
    padding: 0.1em 0.38em;
}
div[data-testid="stCaptionContainer"] p,
.stCaption {
    color: var(--text-muted) !important;
}
label[data-testid="stWidgetLabel"] p {
    color: #b8c4d9 !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
}

/* ===== Floating Sidebar Rail ===== */
section[data-testid="stSidebar"] {
    background: #111520 !important;
    border-right: 1px solid var(--border-subtle) !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.05rem !important;
}
section[data-testid="stSidebar"] h3 {
    color: var(--c-indigo) !important;
    font-size: 1.02rem !important;
    letter-spacing: 0.01em;
}
section[data-testid="stSidebar"] h4 {
    color: var(--c-sky) !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    margin-bottom: 0.35rem !important;
}
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    color: #cbd5e1 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 0.38rem 0.5rem !important;
    transition: all 0.18s ease !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(129, 140, 248, 0.16) !important;
    border-color: var(--border-strong) !important;
    color: #eef2ff !important;
}

/* ===== Sleek Segmented Tabs ===== */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: var(--bg-surface);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid var(--border-subtle);
    margin-bottom: 1.1rem;
}
.stTabs [data-baseweb="tab"] {
    height: 38px;
    border-radius: 10px !important;
    padding: 0 18px !important;
    color: #8896ad !important;
    font-weight: 500 !important;
    font-size: 0.90rem !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    transition: all 0.18s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #dbeafe !important;
    background: rgba(255, 255, 255, 0.04) !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(129, 140, 248, 0.16) !important;
    border-color: rgba(129, 140, 248, 0.38) !important;
    color: #c7d2fe !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

/* ===== Inputs, Expanders, Metrics & Images ===== */
div[data-testid="stExpander"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    overflow: hidden;
}
div[data-testid="stExpander"] summary p {
    color: var(--c-indigo) !important;
    font-weight: 600 !important;
}
div[data-testid="stFileUploader"] section {
    background: var(--bg-surface) !important;
    border: 1px dashed rgba(129, 140, 248, 0.38) !important;
    border-radius: 14px !important;
}
div[data-testid="stMetric"] {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.85rem 1rem !important;
    transition: border-color 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    border-color: rgba(129, 140, 248, 0.32);
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] label p {
    color: #8294b0 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.02em;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    font-variant-numeric: tabular-nums;
    color: var(--c-sky) !important;
}

div[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid var(--border-subtle);
}

/* ===== Custom Obsidian Component Classes ===== */
.pa-hero {
    background: linear-gradient(135deg, rgba(24, 29, 45, 0.94), rgba(18, 22, 34, 0.94));
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.15rem 1.4rem;
    margin-bottom: 0.85rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
}
.pa-hero-title {
    font-size: 1.42rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin: 0;
    line-height: 1.3;
    background: linear-gradient(92deg, #f8fafc 0%, #c7d2fe 58%, #99f6e4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.pa-hero-sub {
    font-size: 0.84rem;
    color: #8b9bb4;
    margin: 0.28rem 0 0 0;
}
.pa-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.pa-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 500;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid var(--border-subtle);
    color: #b8c4d9;
    font-variant-numeric: tabular-nums;
}
.pa-pill-indigo {
    background: rgba(129, 140, 248, 0.14);
    border-color: rgba(129, 140, 248, 0.34);
    color: #c7d2fe;
}
.pa-pill-teal {
    background: rgba(45, 212, 191, 0.12);
    border-color: rgba(45, 212, 191, 0.30);
    color: #5eead4;
}
.pa-pill-amber {
    background: rgba(251, 191, 36, 0.11);
    border-color: rgba(251, 191, 36, 0.30);
    color: #fcd34d;
}

.pa-notice {
    background: rgba(251, 191, 36, 0.06);
    border: 1px solid rgba(251, 191, 36, 0.22);
    border-left: 3px solid #fbbf24;
    border-radius: 12px;
    padding: 0.62rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.82rem;
    color: #cbd5e1;
    line-height: 1.5;
}
.pa-notice strong {
    color: #fcd34d !important;
}

.pa-sidebar-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.72rem 0.85rem;
    margin: 0.45rem 0 0.75rem 0;
    font-size: 0.80rem;
    color: #8294b0;
    line-height: 1.58;
}
.pa-sidebar-card .row {
    display: flex;
    justify-content: space-between;
    margin-bottom: 2px;
}
.pa-sidebar-card .val-indigo { color: var(--c-indigo); font-weight: 600; font-variant-numeric: tabular-nums; }
.pa-sidebar-card .val-sky    { color: var(--c-sky);    font-weight: 600; font-variant-numeric: tabular-nums; }
.pa-sidebar-card .val-teal   { color: var(--c-teal);   font-weight: 600; font-variant-numeric: tabular-nums; }
.pa-sidebar-card .val-amber  { color: var(--c-amber);  font-weight: 600; font-variant-numeric: tabular-nums; }
.pa-sidebar-card .val-muted  { color: #cbd5e1;         font-weight: 600; font-variant-numeric: tabular-nums; }

.pa-mode-card {
    background: rgba(129, 140, 248, 0.07);
    border: 1px solid rgba(129, 140, 248, 0.24);
    border-radius: 12px;
    padding: 0.68rem 0.85rem;
    margin-top: 0.4rem;
    font-size: 0.80rem;
    line-height: 1.52;
    color: #9aa7bd;
}
.pa-mode-card .title-hs  { font-weight: 600; color: var(--c-amber); margin-bottom: 3px; }
.pa-mode-card .title-bal { font-weight: 600; color: var(--c-teal);  margin-bottom: 3px; }
.pa-mode-card .title-hsp { font-weight: 600; color: var(--c-sky);   margin-bottom: 3px; }

.pa-verdict {
    border-radius: 16px;
    padding: 1rem 1.25rem;
    margin: 0.8rem 0 0.9rem 0;
    border: 1px solid var(--border-subtle);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
}
.pa-verdict-pneu {
    background: linear-gradient(135deg, rgba(251, 113, 133, 0.14), rgba(20, 24, 36, 0.96));
    border-color: rgba(251, 113, 133, 0.36);
}
.pa-verdict-norm {
    background: linear-gradient(135deg, rgba(45, 212, 191, 0.13), rgba(20, 24, 36, 0.96));
    border-color: rgba(45, 212, 191, 0.34);
}
.pa-verdict-title-pneu {
    font-size: 1.22rem;
    font-weight: 700;
    color: #fda4af;
    margin: 0;
}
.pa-verdict-title-norm {
    font-size: 1.22rem;
    font-weight: 700;
    color: #5eead4;
    margin: 0;
}
.pa-verdict-sub {
    font-size: 0.82rem;
    color: #9aa7bd;
    margin-top: 3px;
}

.pa-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 15px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
}
.pa-card-title {
    font-size: 0.88rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    margin: 0 0 0.45rem 0;
}
.pa-accent-indigo { color: var(--c-indigo); }
.pa-accent-sky    { color: var(--c-sky); }
.pa-accent-teal   { color: var(--c-teal); }
.pa-accent-amber  { color: var(--c-amber); }
.pa-accent-rose   { color: var(--c-rose); }
.pa-accent-violet { color: var(--c-violet); }

.pa-card-body {
    font-size: 0.83rem;
    color: var(--text-body);
    line-height: 1.64;
    margin: 0;
}

.pa-section-tag {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--c-indigo);
    background: rgba(129, 140, 248, 0.12);
    border: 1px solid rgba(129, 140, 248, 0.28);
    border-radius: 999px;
    padding: 2px 10px;
    margin-bottom: 0.35rem;
}
.pa-section-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: #dbeafe;
}

.pa-fail-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 0.45rem;
    color: #cbd5e1;
    font-size: 0.86rem;
}
.pa-badge-fp {
    background: rgba(251, 191, 36, 0.14);
    color: #fcd34d;
    border: 1px solid rgba(251, 191, 36, 0.35);
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
}
.pa-badge-fn {
    background: rgba(251, 113, 133, 0.14);
    color: #fda4af;
    border: 1px solid rgba(251, 113, 133, 0.35);
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
}
.pa-img-label {
    font-size: 0.83rem;
    font-weight: 600;
    color: var(--c-sky);
    margin-bottom: 0.4rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.pa-img-label-cam {
    color: var(--c-indigo);
}
.pa-img-meta {
    font-size: 0.75rem;
    font-weight: 400;
    color: #7c8ca6;
    font-variant-numeric: tabular-nums;
}
</style>
"""


def inject_obsidian_theme() -> None:
    st.markdown(OBSIDIAN_CSS, unsafe_allow_html=True)


def inject_kpi_colors(prob_color: str, roi_color: str) -> None:
    """Apply semantic value colors to the 4 Tab-1 KPI metric cards without breaking st.metric."""
    st.markdown(
        f"""
        <style>
        div[data-testid="stTabs"] div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"]:nth-child(1) div[data-testid="stMetricValue"] {{
            color: {prob_color} !important;
        }}
        div[data-testid="stTabs"] div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"]:nth-child(2) div[data-testid="stMetricValue"] {{
            color: #a5b4fc !important;
        }}
        div[data-testid="stTabs"] div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"]:nth-child(3) div[data-testid="stMetricValue"] {{
            color: {roi_color} !important;
        }}
        div[data-testid="stTabs"] div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"]:nth-child(4) div[data-testid="stMetricValue"] {{
            color: #c4b5fd !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header(title: str, subtitle: str, model_label: str, device: str) -> None:
    dev_pill = "GPU · CUDA" if device == "cuda" else "CPU · Fallback"
    dev_cls = "pa-pill-teal" if device == "cuda" else "pa-pill-amber"
    st.markdown(
        f"""
        <div class="pa-hero">
            <div>
                <div class="pa-hero-title">🫁 {html.escape(title)}</div>
                <div class="pa-hero-sub">{html.escape(subtitle)}</div>
            </div>
            <div class="pa-pills">
                <span class="pa-pill pa-pill-indigo">模型 · {html.escape(model_label)}</span>
                <span class="pa-pill {dev_cls}">● {dev_pill}</span>
                <span class="pa-pill">仅教学演示</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_slim_disclaimer(text: str) -> None:
    st.markdown(
        f'<div class="pa-notice"><strong>教学免责声明</strong> · {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_sidebar_spec_card(
    arch: str,
    size_mb: float,
    device: str,
    val_auc: float,
    test_auc: float | None = None,
) -> None:
    dev_cls = "val-teal" if device == "cuda" else "val-amber"
    test_row = (
        f'<div class="row"><span>Test ROC-AUC</span><span class="val-teal">{test_auc:.4f}</span></div>'
        if test_auc is not None
        else ""
    )
    st.markdown(
        f"""
        <div class="pa-sidebar-card">
            <div class="row"><span>网络架构</span><span class="val-indigo">{html.escape(arch)}</span></div>
            <div class="row"><span>权重体积</span><span class="val-muted">{size_mb:.1f} MB</span></div>
            <div class="row"><span>推理设备</span><span class="{dev_cls}">{html.escape(device.upper())}</span></div>
            <div class="row"><span>Val ROC-AUC</span><span class="val-sky">{val_auc:.4f}</span></div>
            {test_row}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mode_card(mode_key: str, badge: str, desc: str) -> None:
    tcls = {
        "high_sensitivity": "title-hs",
        "balanced": "title-bal",
        "high_specificity": "title-hsp",
    }.get(mode_key, "title-bal")
    st.markdown(
        f"""
        <div class="pa-mode-card">
            <div class="{tcls}">{html.escape(badge)}</div>
            <div>{html.escape(desc)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_verdict_banner(pred_label: str, verdict_text: str, mode_badge: str, prob_text: str, threshold: float) -> None:
    is_pneu = pred_label == "PNEUMONIA"
    box_cls = "pa-verdict-pneu" if is_pneu else "pa-verdict-norm"
    title_cls = "pa-verdict-title-pneu" if is_pneu else "pa-verdict-title-norm"
    sub = (
        f"肺炎预测概率 {prob_text} ≥ 当前判定阈值 {threshold:.4f}，触发疑似肺炎提示"
        if is_pneu
        else f"肺炎预测概率 {prob_text} < 当前判定阈值 {threshold:.4f}，暂未达到肺炎提示阈值"
    )
    st.markdown(
        f"""
        <div class="pa-verdict {box_cls}">
            <div>
                <div class="{title_cls}">{html.escape(verdict_text)}</div>
                <div class="pa-verdict-sub">{html.escape(sub)}</div>
            </div>
            <span class="pa-pill pa-pill-indigo">{html.escape(mode_badge)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_card(title: str, body_html: str, accent: str = "indigo") -> None:
    accent_cls = f"pa-accent-{accent}"
    st.markdown(
        f"""
        <div class="pa-card">
            <div class="pa-card-title {accent_cls}">{html.escape(title)}</div>
            <div class="pa-card-body">{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(tag: str, title: str) -> None:
    st.markdown(
        f'<div style="margin-top:0.35rem;margin-bottom:0.55rem;"><span class="pa-section-tag">{html.escape(tag)}</span>'
        f'<div class="pa-section-title">{html.escape(title)}</div></div>',
        unsafe_allow_html=True,
    )
