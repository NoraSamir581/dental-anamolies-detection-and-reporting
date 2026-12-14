"""Reusable presentation components (HTML/CSS + Plotly)."""
from __future__ import annotations

from html import escape
from typing import Iterable, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import DISCLAIMER

ICONS = {
    "tooth": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M12 3.5c-2.2 0-3.1 1.1-4.6 1.1C5.6 4.6 4 6.4 4 9.3c0 2.4 1 4.2 1.7 6.1.5 1.4.7 5.1 2.5 5.1 1.6 0 1.3-2.7 1.9-4.4.3-.9.8-1.4 1.9-1.4s1.6.5 1.9 1.4c.6 1.7.3 4.4 1.9 4.4 1.8 0 2-3.7 2.5-5.1.7-1.9 1.7-3.7 1.7-6.1 0-2.9-1.6-4.7-3.4-4.7-1.5 0-2.4-1.1-4.6-1.1Z"/></svg>',
    "image": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="1.6"/><path d="m4 18 5-5 3 3 3-4 5 6"/></svg>',
    "note": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M6 3h9l4 4v14H6z"/><path d="M15 3v5h4M9 12h7M9 16h7"/></svg>',
    "link": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M10 13a5 5 0 0 0 7.1 0l2-2a5 5 0 0 0-7.1-7.1l-1.1 1.1"/><path d="M14 11a5 5 0 0 0-7.1 0l-2 2A5 5 0 0 0 12 20.1l1.1-1.1"/></svg>',
    "shield": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M12 3 5 6v6c0 4.4 3 7.4 7 9 4-1.6 7-4.6 7-9V6z"/><path d="m9 12 2 2 4-4"/></svg>',
    "database": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v6c0 1.7 3.1 3 7 3s7-1.3 7-3V6"/><path d="M5 12v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6"/></svg>',
    "cpu": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><rect x="7" y="7" width="10" height="10" rx="2"/><path d="M9 3v4M15 3v4M9 17v4M15 17v4M3 9h4M3 15h4M17 9h4M17 15h4"/></svg>',
    "report": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M7 3h7l4 4v14H7z"/><path d="M14 3v5h4M10 13h6M10 17h6M10 9h2"/></svg>',
    "spark": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="m12 3 1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7z"/><path d="M18 16.5 19 19l2.5 1-2.5 1-1 2.5-1-2.5-2.5-1 2.5-1z"/></svg>',
    "alert": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M12 3 2.5 20h19z"/><path d="M12 9v5M12 17h.01"/></svg>',
    "check": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="m4 12 5 5L20 6"/></svg>',
}


def esc(value) -> str:
    return escape("" if value is None else str(value))


def page_header(eyebrow: str, title: str, subtitle: str = "", right: str = "") -> None:
    cols = st.columns([0.78, 0.22]) if right else st.columns([1])
    with cols[0]:
        st.markdown(
            f'<div class="eyebrow">{esc(eyebrow)}</div>'
            f'<div class="page-title">{esc(title)}</div>'
            + (f'<div class="page-sub">{esc(subtitle)}</div>' if subtitle else ""),
            unsafe_allow_html=True,
        )
    if right:
        with cols[1]:
            st.markdown(f'<div style="text-align:right;padding-top:14px">{right}</div>', unsafe_allow_html=True)


def section(title: str, note: str = "", right: str = "") -> None:
    st.markdown(
        f'<div class="section-head"><div><div class="section-title">{esc(title)}</div>'
        + (f'<div class="section-note">{esc(note)}</div>' if note else "")
        + f'</div><div>{right}</div></div>',
        unsafe_allow_html=True,
    )


def status_pill(text: str, tone: str = "gray") -> str:
    tones = {"green": "pill-green", "teal": "pill-teal", "amber": "pill-amber",
             "red": "pill-red", "gray": "pill-gray"}
    return f'<span class="pill {tones.get(tone, "pill-gray")}"><span class="pill-dot"></span>{esc(text)}</span>'


def reliability_tone(reliability: Optional[str]) -> str:
    return {"good": "green", "acceptable": "teal", "weak": "amber",
            "insufficient_support": "red", None: "gray"}.get(reliability, "gray")


def metric_card(label: str, value: str, sub: str = "", icon: str = "tooth", tone: str = "teal") -> str:
    icon_svg = ICONS.get(icon, ICONS["tooth"])
    return (
        f'<div class="metric-card"><div class="metric-icon" style="color:{_tone_color(tone)}">{icon_svg}</div>'
        f'<div class="metric-label">{esc(label)}</div>'
        f'<div class="metric-value">{esc(value)}</div>'
        f'<div class="metric-sub">{esc(sub)}</div></div>'
    )


def _tone_color(tone: str) -> str:
    return {"teal": "#0F4C5C", "accent": "#2A9D8F", "amber": "#B45309",
            "red": "#B42318", "green": "#157F5B"}.get(tone, "#0F4C5C")


def metric_row(cards: Iterable[dict]) -> None:
    cards = list(cards)
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        with col:
            st.markdown(metric_card(**card), unsafe_allow_html=True)


def card(title: str, body_html: str, variant: str = "") -> str:
    cls = "card" + (f" card-{variant}" if variant else "")
    return f'<div class="{cls}"><div class="card-title">{esc(title)}</div><div class="card-text">{body_html}</div></div>'


def finding_card(finding: dict, source_label: str = "Model score") -> str:
    score = finding.get("score")
    threshold = finding.get("decision_threshold")
    score_txt = "—" if score is None else f"{float(score):.3f}"
    thr_txt = "—" if threshold is None else f"{float(threshold):.3f}"
    pct = 0 if score is None else max(0, min(100, float(score) * 100))
    above = finding.get("above_threshold", True)
    reliability = finding.get("reliability")
    label = finding.get("label_display") or finding.get("label")
    perf = finding.get("model_performance") or {}
    perf_txt = ""
    if perf.get("test_f1") is not None:
        perf_txt = f"Test F1 {float(perf['test_f1']):.2f}"
    elif perf.get("test_auroc") is not None:
        perf_txt = f"Test AUROC {float(perf['test_auroc']):.2f}"
    rel = status_pill(f"Reliability: {str(reliability).replace('_', ' ')}", reliability_tone(reliability)) if reliability else ""
    return (
        f'<div class="finding"><div class="finding-head"><div>'
        f'<div class="finding-name">{esc(label)}</div>'
        f'<div class="finding-meta">{esc(source_label)} · threshold {esc(thr_txt)}'
        + (f' · {esc(perf_txt)}' if perf_txt else "") + "</div></div>"
        + rel + "</div>"
        f'<div class="score-wrap"><div class="score-row"><span>Model score</span><b>{esc(score_txt)}</b></div>'
        f'<div class="score-bar"><div class="score-fill{" score-fill-low" if not above else ""}" '
        f'style="width:{pct:.1f}%"></div></div></div></div>'
    )


def score_chart(scores: list[dict], key: str, title: str = "", height: Optional[int] = None) -> None:
    if not scores:
        return
    ordered = sorted(scores, key=lambda d: d.get("score", 0))
    labels = [d.get("label_display") or d.get("label") or "" for d in ordered]
    values = [d.get("score", 0) for d in ordered]
    thresholds = [d.get("decision_threshold", 0.5) for d in ordered]
    colors = ["#2A9D8F" if d.get("above_threshold") else "#C9D8D6" for d in ordered]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:.2f}" for v in values], textposition="outside",
        hovertemplate="<b>%{y}</b><br>score %{x:.3f}<extra></extra>",
        name="Model score",
    ))
    fig.add_trace(go.Scatter(
        x=thresholds, y=labels, mode="markers",
        marker=dict(symbol="line-ns-open", size=13, color="#B42318", line=dict(width=1.6)),
        hovertemplate="<b>%{y}</b><br>threshold %{x:.3f}<extra></extra>",
        name="Decision threshold",
    ))
    fig.update_layout(
        title=None, height=height or max(300, 30 * len(labels) + 90),
        margin=dict(l=10, r=30, t=10, b=10),
        xaxis=dict(range=[0, 1.05], gridcolor="#E8F0EE", zeroline=False, title="Score (0-1)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(size=11)),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        font=dict(family="Inter, Segoe UI, sans-serif", size=11, color="#12262B"),
        bargap=0.35,
    )
    if title:
        st.caption(title)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def alert(kind: str, text: str, title: str = "") -> None:
    cls = {"info": "note-info", "warn": "note-warn", "danger": "note-danger",
           "success": "note-success"}.get(kind, "note-info")
    prefix = f"<b>{esc(title)}</b><br/>" if title else ""
    st.markdown(f'<div class="note-box {cls}">{prefix}{esc(text)}</div>', unsafe_allow_html=True)


def empty_state(title: str, text: str, icon: str = "spark") -> None:
    svg = ICONS.get(icon, ICONS["spark"])
    st.markdown(
        f'<div class="card" style="text-align:center;padding:46px 30px">'
        f'<div style="width:54px;height:54px;margin:0 auto 12px;border-radius:16px;background:#E8F4F2;color:#2A9D8F;'
        f'display:flex;align-items:center;justify-content:center">{svg}</div>'
        f'<div style="font-family:Manrope,Inter,sans-serif;font-size:1.1rem;font-weight:800;color:#0A3542">{esc(title)}</div>'
        f'<div style="color:#5E7379;font-size:0.88rem;max-width:520px;margin:6px auto 0;line-height:1.6">{esc(text)}</div>'
        f'</div>', unsafe_allow_html=True)


def workflow_strip() -> None:
    steps = [
        ("01", "Capture", "Dental photographs"),
        ("02", "Visual AI", "ResNet18 findings"),
        ("03", "Clinical AI", "BiomedBERT findings"),
        ("04", "Fusion", "Label-family evidence"),
        ("05", "Report", "JSON + PDF"),
    ]
    html = '<div class="workflow">' + "".join(
        f'<div class="workflow-step"><div class="workflow-num">{n}</div><b>{esc(t)}</b><span>{esc(s)}</span></div>'
        for n, t, s in steps
    ) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


def chip_list(items: Iterable[str], variant: str = "") -> str:
    cls = "chip" + (f" chip-{variant}" if variant else "")
    return '<div class="chips">' + "".join(f'<span class="{cls}">{esc(i)}</span>' for i in items) + "</div>"


def kv_list(items: dict) -> str:
    return '<div class="kv">' + "".join(
        f'<div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>' for k, v in items.items()
    ) + "</div>"


def divider() -> None:
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


def disclaimer_box() -> None:
    st.markdown(
        f'<div class="note-box note-warn"><b>Clinical safety notice</b><br/>{esc(DISCLAIMER)}</div>',
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        '<div class="footer-note">Dentivue · Multimodal Dental Assistant · '
        'Research and educational prototype. Model outputs are uncalibrated scores, not diagnoses.</div>',
        unsafe_allow_html=True,
    )


def status_tone(status: Optional[str]) -> str:
    return {"corroborated": "green", "image_only": "teal", "note_only": "amber",
            "discordant": "red", "ok": "green", "review_required": "amber",
            "no_positive_findings": "gray", "no_evidence": "red",
            "model_unavailable": "red", "invalid_input": "amber"}.get(status or "", "gray")


def family_badge(family: dict) -> str:
    status = family.get("status")
    label = {"corroborated": "Supported by both", "image_only": "Image only",
             "note_only": "Note only", "discordant": "Discordant"}.get(status, status or "")
    return status_pill(label, status_tone(status))


def dataframe(rows: list[dict], columns: Optional[list[str]] = None, **kwargs) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    if columns:
        df = df[[c for c in columns if c in df.columns]]
    st.dataframe(df, width="stretch", hide_index=True, **kwargs)
