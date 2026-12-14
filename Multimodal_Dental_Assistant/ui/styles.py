"""Global visual system for the Streamlit application."""
from __future__ import annotations

import streamlit as st

PALETTE = {
    "ink": "#12262B",
    "muted": "#5E7379",
    "teal": "#0F4C5C",
    "teal_dark": "#0A3542",
    "accent": "#2A9D8F",
    "mint": "#E8F4F2",
    "mint_2": "#F4FAF9",
    "sand": "#F7F1E8",
    "coral": "#E76F51",
    "amber": "#B45309",
    "red": "#B42318",
    "green": "#157F5B",
    "line": "#D8E5E2",
    "white": "#FFFFFF",
}

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  --ink: #12262B;
  --muted: #5E7379;
  --teal: #0F4C5C;
  --teal-dark: #0A3542;
  --accent: #2A9D8F;
  --mint: #E8F4F2;
  --mint-2: #F4FAF9;
  --sand: #F7F1E8;
  --coral: #E76F51;
  --amber: #B45309;
  --red: #B42318;
  --green: #157F5B;
  --line: #D8E5E2;
  --radius: 16px;
  --shadow: 0 10px 30px rgba(15, 76, 92, 0.07);
}

html, body, [class*="css"] {
  font-family: "Inter", -apple-system, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  color: var(--ink);
}

.stApp {
  background:
    radial-gradient(1200px 500px at 82% -10%, rgba(42,157,143,0.10), transparent 60%),
    radial-gradient(900px 380px at 0% 0%, rgba(15,76,92,0.06), transparent 55%),
    linear-gradient(180deg, #F7FBFA 0%, #F2F8F7 100%);
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

.block-container {
  padding-top: 1.5rem;
  padding-bottom: 3rem;
  max-width: 1240px;
}

/* ---------------------------------------------------------------- sidebar */
[data-testid="stSidebar"] {
  background:
    radial-gradient(420px 260px at 20% 0%, rgba(42,157,143,0.28), transparent 65%),
    linear-gradient(180deg, #0B3C49 0%, #082B34 100%);
  border-right: 1px solid rgba(255,255,255,0.07);
}
[data-testid="stSidebar"] * { color: #EAF6F4; }
[data-testid="stSidebar"] .block-container { padding-top: 1.1rem; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.10); }

.sidebar-brand {
  display: flex; gap: 12px; align-items: center;
  padding: 6px 4px 16px 4px;
}
.sidebar-mark {
  width: 42px; height: 42px; border-radius: 13px;
  background: linear-gradient(135deg, #2A9D8F 0%, #7FD1C4 100%);
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 8px 22px rgba(42,157,143,0.35);
}
.sidebar-mark svg { width: 24px; height: 24px; }
.sidebar-title { font-family: "Manrope", "Inter", sans-serif; font-weight: 800; font-size: 1.15rem; letter-spacing: -0.02em; }
.sidebar-sub { font-size: 0.72rem; color: #9FC9C4; letter-spacing: 0.08em; text-transform: uppercase; margin-top: 2px; }

[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
  padding: 10px 12px;
  border-radius: 11px;
  border: 1px solid transparent;
  transition: all 0.15s ease;
  cursor: pointer;
  font-weight: 500;
  font-size: 0.92rem;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
  background: rgba(255,255,255,0.06);
  border-color: rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg, rgba(42,157,143,0.30), rgba(42,157,143,0.12));
  border-color: rgba(127,209,196,0.45);
  box-shadow: inset 3px 0 0 #7FD1C4;
}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }

.sidebar-status {
  background: rgba(255,255,255,0.05);
  border: 1px solid rgba(255,255,255,0.09);
  border-radius: 12px;
  padding: 10px 12px;
  margin-top: 6px;
  font-size: 0.78rem;
  color: #CFE7E3;
}
.sidebar-status b { color: #FFFFFF; }
.sidebar-status .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; }
.dot-green { background: #42D392; box-shadow: 0 0 0 3px rgba(66,211,146,0.16); }
.dot-amber { background: #F3B664; box-shadow: 0 0 0 3px rgba(243,182,100,0.16); }
.dot-red { background: #FF7A6B; box-shadow: 0 0 0 3px rgba(255,122,107,0.16); }

/* ---------------------------------------------------------------- typography */
.eyebrow {
  display: inline-flex; align-items: center; gap: 8px;
  font-size: 0.70rem; font-weight: 700; letter-spacing: 0.14em;
  text-transform: uppercase; color: var(--accent);
  margin-bottom: 6px;
}
.eyebrow::before { content: ""; width: 18px; height: 2px; background: var(--accent); border-radius: 2px; }
.page-title {
  font-family: "Manrope", "Inter", sans-serif;
  font-size: clamp(1.75rem, 3.2vw, 2.55rem);
  line-height: 1.08; font-weight: 800; letter-spacing: -0.035em; color: var(--teal-dark);
  margin: 0 0 8px 0;
}
.page-sub { color: var(--muted); font-size: 0.98rem; line-height: 1.6; max-width: 860px; margin-bottom: 10px; }
.section-head { display: flex; align-items: end; justify-content: space-between; gap: 16px; margin: 26px 0 10px 0; }
.section-title { font-family: "Manrope", "Inter", sans-serif; font-size: 1.15rem; font-weight: 800; color: var(--teal-dark); letter-spacing: -0.02em; }
.section-note { color: var(--muted); font-size: 0.82rem; }

/* ---------------------------------------------------------------- cards */
.card {
  background: rgba(255,255,255,0.92);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 18px 20px;
  box-shadow: var(--shadow);
  height: 100%;
}
.card-tight { padding: 14px 16px; }
.card-title { font-family: "Manrope", "Inter", sans-serif; font-weight: 700; font-size: 0.95rem; color: var(--teal-dark); margin-bottom: 4px; }
.card-text { color: var(--muted); font-size: 0.84rem; line-height: 1.55; }
.card-accent { border-left: 4px solid var(--accent); }
.card-sand { background: linear-gradient(180deg, #FFFDF8 0%, #FBF5EA 100%); border-color: #EADCC6; }
.card-mint { background: linear-gradient(180deg, #F7FCFB 0%, #EAF6F3 100%); border-color: #CFE7E2; }

.metric-card {
  background: linear-gradient(180deg, #FFFFFF 0%, #F8FCFB 100%);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 16px 18px;
  box-shadow: var(--shadow);
  min-height: 112px;
  position: relative;
  overflow: hidden;
}
.metric-card::after {
  content: ""; position: absolute; right: -30px; top: -30px; width: 90px; height: 90px;
  border-radius: 50%; background: rgba(42,157,143,0.07);
}
.metric-label { font-size: 0.70rem; text-transform: uppercase; letter-spacing: 0.10em; font-weight: 700; color: var(--muted); }
.metric-value { font-family: "Manrope", "Inter", sans-serif; font-size: 1.55rem; font-weight: 800; color: var(--teal-dark); margin-top: 6px; letter-spacing: -0.03em; }
.metric-sub { font-size: 0.76rem; color: var(--muted); margin-top: 2px; }
.metric-icon { position: relative; z-index: 1; margin-bottom: 6px; width: 26px; height: 26px; color: var(--accent); }

/* ---------------------------------------------------------------- pills */
.pill {
  display: inline-flex; align-items: center; gap: 6px;
  border-radius: 999px; padding: 4px 10px;
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.02em;
  border: 1px solid transparent; white-space: nowrap;
}
.pill-green { background: #E7F8F1; color: #0E6B4C; border-color: #BFE9D8; }
.pill-teal { background: #E6F2F4; color: #0F4C5C; border-color: #C6E0E5; }
.pill-amber { background: #FFF4E5; color: #9A4D00; border-color: #F5D6A6; }
.pill-red { background: #FDECEA; color: #A1291D; border-color: #F5C2BC; }
.pill-gray { background: #F1F5F5; color: #5E7379; border-color: #DDE7E6; }
.pill-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }

/* ---------------------------------------------------------------- findings */
.finding {
  background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px;
  padding: 14px 16px; margin-bottom: 10px;
}
.finding-head { display: flex; justify-content: space-between; gap: 12px; align-items: start; }
.finding-name { font-weight: 700; color: var(--teal-dark); font-size: 0.95rem; }
.finding-meta { font-size: 0.74rem; color: var(--muted); margin-top: 3px; }
.score-wrap { margin-top: 10px; }
.score-row { display: flex; justify-content: space-between; font-size: 0.72rem; color: var(--muted); margin-bottom: 4px; }
.score-bar { height: 7px; border-radius: 999px; background: #EEF4F3; overflow: hidden; }
.score-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #2A9D8F, #7FD1C4); }
.score-fill-low { background: linear-gradient(90deg, #B9C7C5, #DCE7E5); }

.evidence-line { display: flex; gap: 10px; align-items: start; padding: 7px 0; border-bottom: 1px dashed #E3ECEA; }
.evidence-line:last-child { border-bottom: none; }
.evidence-label { font-size: 0.78rem; font-weight: 600; color: var(--ink); min-width: 128px; }
.evidence-value { font-size: 0.78rem; color: var(--muted); }

/* ---------------------------------------------------------------- chips */
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
.chip {
  display: inline-flex; align-items: center; gap: 6px;
  background: var(--mint); color: var(--teal);
  border: 1px solid #CFE7E2; border-radius: 999px;
  padding: 5px 11px; font-size: 0.76rem; font-weight: 600;
}
.chip-sand { background: var(--sand); color: #7A5A2E; border-color: #EADCC6; }
.chip-red { background: #FDECEA; color: var(--red); border-color: #F5C2BC; }

/* ---------------------------------------------------------------- alerts */
.note-box {
  border-radius: 14px; padding: 14px 16px; font-size: 0.84rem; line-height: 1.55;
  border: 1px solid; margin: 8px 0;
}
.note-info { background: #EDF7F6; border-color: #C9E8E3; color: #145C55; }
.note-warn { background: #FFF8EC; border-color: #F3DCB0; color: #8A4B00; }
.note-danger { background: #FDF0EE; border-color: #F3C8C2; color: #92261B; }
.note-success { background: #EDF9F3; border-color: #C4E8D6; color: #0F6346; }
.note-box b { color: inherit; }

/* ---------------------------------------------------------------- native widgets */
.stButton > button {
  border-radius: 11px; font-weight: 700; border: 1px solid var(--line);
  padding: 0.55rem 1.05rem; transition: all 0.15s ease;
}
.stButton > button[kind="primary"], .stDownloadButton > button {
  background: linear-gradient(135deg, #0F4C5C 0%, #2A9D8F 100%);
  color: white; border: none;
  box-shadow: 0 8px 20px rgba(15,76,92,0.20);
}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {
  transform: translateY(-1px); box-shadow: 0 12px 24px rgba(15,76,92,0.25); color: #fff;
}
.stButton > button[kind="secondary"] { background: white; color: var(--teal); }
.stDownloadButton > button { width: 100%; }

[data-testid="stFileUploaderDropzone"] {
  background: linear-gradient(180deg, #FBFEFD 0%, #F0F8F6 100%);
  border: 1.5px dashed #9DCFC6;
  border-radius: var(--radius);
  padding: 22px;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent); background: #F2FBF9; }

div[data-testid="stExpander"] {
  border: 1px solid var(--line); border-radius: 14px; background: rgba(255,255,255,0.75);
  overflow: hidden;
}
div[data-testid="stExpander"] summary { font-weight: 600; color: var(--teal-dark); }

[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: var(--radius); border-color: var(--line);
  background: rgba(255,255,255,0.78);
}

[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea, [data-testid="stNumberInput"] input {
  border-radius: 10px; border-color: #CFE0DD; background: #FCFEFD;
}
[data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus {
  border-color: var(--accent); box-shadow: 0 0 0 3px rgba(42,157,143,0.13);
}

[data-testid="stTabs"] button { font-weight: 600; color: var(--muted); }
[data-testid="stTabs"] button[aria-selected="true"] { color: var(--teal); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: var(--accent); }

[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid var(--line); }

[data-testid="stProgress"] > div > div { background: var(--accent); }
[data-testid="stSpinner"] { color: var(--teal); }

/* workflow strip */
.workflow { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin: 10px 0 4px; }
.workflow-step {
  background: white; border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px;
  position: relative;
}
.workflow-step b { display: block; font-size: 0.78rem; color: var(--teal-dark); }
.workflow-step span { font-size: 0.68rem; color: var(--muted); }
.workflow-num {
  width: 20px; height: 20px; border-radius: 6px; background: var(--mint); color: var(--teal);
  display: inline-flex; align-items: center; justify-content: center;
  font-size: 0.68rem; font-weight: 800; margin-bottom: 6px;
}
@media (max-width: 900px) { .workflow { grid-template-columns: 1fr 1fr; } }

.divider { height: 1px; background: var(--line); margin: 22px 0; }

.kv { display: grid; grid-template-columns: 150px 1fr; gap: 8px 12px; font-size: 0.82rem; }
.kv .k { color: var(--muted); }
.kv .v { color: var(--ink); font-weight: 500; word-break: break-word; }

.footer-note {
  text-align: center; color: #7E918E; font-size: 0.72rem; line-height: 1.6;
  padding: 26px 0 8px; border-top: 1px solid var(--line); margin-top: 30px;
}
</style>
"""


def inject_styles() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
