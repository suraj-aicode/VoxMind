from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
import os
from pathlib import Path
import re
import tempfile
import time
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import analyze_transcript
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Pipeline Metadata (key, icon, label, subtitle, est_seconds) ───────────────
PIPELINE_STEPS = [
    ("audio",      "🔊", "Audio Processing", "Downloading & chunking audio stream",       8),
    ("transcript", "📝", "Transcription",    "Transcribing speech with local Whisper",   40),
    ("analyze",    "✨", "AI Analysis",      "Title, summary & extractions in 1 call",    5),
    ("rag",        "🧠", "RAG Engine",       "Building vector index in parallel",         8),
]
TOTAL_EST_SECONDS = sum(s[4] for s in PIPELINE_STEPS)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500;600&display=swap');

:root {
    --bg: #08080e;
    --surface: #101018;
    --surface-2: #181824;
    --border: #262638;
    --border-bright: #3b3b5c;
    --accent: #7c3aed;
    --accent-glow: #a78bfa;
    --accent-2: #06b6d4;
    --text: #ededf5;
    --text-muted: #8282ad;
    --success: #10b981;
    --warning: #f59e0b;
    --danger: #ef4444;
}

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

.stApp {
    background: var(--bg) !important;
    overflow-x: hidden;
}

/* Animated subtle grid */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(124, 58, 237, 0.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(6, 182, 212, 0.035) 1px, transparent 1px);
    background-size: 48px 48px;
    animation: gridDrift 28s linear infinite;
    pointer-events: none;
    z-index: 0;
}

/* Ambient glowing orbs */
.stApp::after {
    content: '';
    position: fixed;
    top: -180px;
    right: -140px;
    width: 520px;
    height: 520px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(124, 58, 237, 0.16) 0%, rgba(6, 182, 212, 0.06) 45%, transparent 72%);
    filter: blur(40px);
    animation: orbFloat 12s ease-in-out infinite alternate;
    pointer-events: none;
    z-index: 0;
}

@keyframes gridDrift {
    0%   { background-position: 0 0, 0 0; }
    100% { background-position: 48px 48px, 48px 48px; }
}

@keyframes orbFloat {
    0%   { transform: translate(0, 0) scale(1); }
    100% { transform: translate(-45px, 35px) scale(1.1); }
}

@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}

@keyframes shimmer {
    0%   { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.45; transform: scale(0.88); }
}

@keyframes spin {
    to { transform: rotate(360deg); }
}

@keyframes waveBar {
    0%, 100% { height: 8px; opacity: 0.5; }
    50%      { height: 28px; opacity: 1; }
}

@keyframes typingBounce {
    0%, 80%, 100% { transform: translateY(0); opacity: 0.4; }
    40%           { transform: translateY(-5px); opacity: 1; }
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d15 0%, #10101a 100%) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

/* ── Headings ── */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Syne', sans-serif !important;
    color: var(--text) !important;
}

/* ── Hero Title ── */
.hero-wrap {
    animation: fadeSlideUp 0.5s ease both;
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2rem, 4.5vw, 3.3rem);
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(120deg, #ffffff 0%, var(--accent-glow) 42%, var(--accent-2) 78%, #ffffff 100%);
    background-size: 220% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shimmer 7s linear infinite;
}

.hero-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--text-muted);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}

/* ── Cards ── */
.card {
    background: rgba(16, 16, 24, 0.92);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(8px);
    transition: border-color 0.25s ease, transform 0.25s ease, box-shadow 0.25s ease;
    animation: fadeSlideUp 0.45s ease both;
}

.card-d1 { animation-delay: 0.05s; }
.card-d2 { animation-delay: 0.12s; }
.card-d3 { animation-delay: 0.18s; }
.card-d4 { animation-delay: 0.24s; }

.card:hover {
    border-color: rgba(124, 58, 237, 0.65);
    transform: translateY(-2px);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35), 0 0 24px rgba(124, 58, 237, 0.12);
}

.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, var(--accent), var(--accent-2));
}

.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.card-content {
    font-size: 0.855rem;
    line-height: 1.75;
    color: var(--text);
}

.card-content ul, .card-content ol {
    margin: 0.25rem 0 0 1.15rem;
    padding: 0;
}

.card-content li {
    margin-bottom: 0.45rem;
}

.card-content strong {
    color: #ffffff;
    font-weight: 600;
}

/* ── Stat Pills ── */
.stats-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.1rem;
    animation: fadeSlideUp 0.4s ease both;
}

.stat-pill {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.stat-pill:hover {
    border-color: var(--border-bright);
    transform: translateY(-1px);
}

.stat-label {
    font-size: 0.62rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.25rem;
}

.stat-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--text);
}

.stat-accent { color: var(--accent-2); }
.stat-green  { color: var(--success); }

/* ── Badges ── */
.badge {
    display: inline-block;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-size: 0.64rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.badge-purple { background: rgba(124,58,237,0.18); color: var(--accent-glow); border: 1px solid rgba(124,58,237,0.35); }
.badge-cyan   { background: rgba(6,182,212,0.14);  color: var(--accent-2);    border: 1px solid rgba(6,182,212,0.35); }
.badge-green  { background: rgba(16,185,129,0.14); color: var(--success);     border: 1px solid rgba(16,185,129,0.35); }

/* ── Inputs & Buttons ── */
.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(124,58,237,0.2) !important;
}

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: linear-gradient(135deg, var(--accent) 0%, #5b21b6 60%, #4338ca 100%) !important;
    background-size: 180% auto !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.84rem !important;
    letter-spacing: 0.06em !important;
    padding: 0.62rem 1.4rem !important;
    transition: all 0.25s ease !important;
    text-transform: uppercase !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background-position: right center !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 26px rgba(124,58,237,0.42) !important;
}

.stButton > button[kind="secondary"],
.stDownloadButton > button {
    background: var(--surface-2) !important;
    border: 1px solid var(--border-bright) !important;
    color: var(--text) !important;
}

.stDownloadButton > button:hover {
    border-color: var(--accent-2) !important;
    box-shadow: 0 8px 20px rgba(6,182,212,0.2) !important;
}

/* ── Sidebar Step List ── */
.status-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    padding: 0.58rem 0.78rem;
    background: var(--surface-2);
    border-radius: 9px;
    margin: 0.35rem 0;
    border: 1px solid var(--border);
    font-size: 0.74rem;
    transition: all 0.25s ease;
}

.status-bar-active {
    border-color: rgba(124, 58, 237, 0.7);
    background: rgba(124, 58, 237, 0.12);
    box-shadow: 0 0 16px rgba(124, 58, 237, 0.18);
}

.status-bar-done {
    border-color: rgba(16, 185, 129, 0.35);
    background: rgba(16, 185, 129, 0.06);
}

.status-left {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.status-time {
    font-size: 0.68rem;
    color: var(--text-muted);
    white-space: nowrap;
}

.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

.dot-active  { background: var(--accent-glow); box-shadow: 0 0 10px var(--accent-glow); animation: pulse 1.2s infinite; }
.dot-done    { background: var(--success); box-shadow: 0 0 8px rgba(16,185,129,0.6); }
.dot-pending { background: var(--border-bright); }

/* ── Timing Bars ── */
.timing-row {
    display: grid;
    grid-template-columns: 155px 1fr 56px;
    align-items: center;
    gap: 0.75rem;
    margin: 0.45rem 0;
    font-size: 0.76rem;
}

.timing-track {
    height: 7px;
    background: var(--surface-2);
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
}

.timing-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
}

/* ── Chat ── */
.chat-container {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.25rem;
    max-height: 440px;
    overflow-y: auto;
    margin-bottom: 1rem;
}

.chat-msg {
    margin-bottom: 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    animation: fadeSlideUp 0.3s ease both;
}

.chat-label {
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}

.chat-bubble {
    display: inline-block;
    padding: 0.7rem 1rem;
    border-radius: 12px;
    font-size: 0.84rem;
    line-height: 1.65;
    max-width: 88%;
}

.user-label  { color: var(--accent-glow); }
.bot-label   { color: var(--accent-2); }

.user-bubble { background: rgba(124,58,237,0.16); border: 1px solid rgba(124,58,237,0.32); align-self: flex-end; }
.bot-bubble  { background: rgba(6,182,212,0.10);  border: 1px solid rgba(6,182,212,0.28);  align-self: flex-start; }

/* Typing indicator */
.typing-dots {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 0.75rem 1.05rem;
    background: rgba(6,182,212,0.1);
    border: 1px solid rgba(6,182,212,0.28);
    border-radius: 12px;
}

.typing-dots span {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent-2);
    animation: typingBounce 1.2s infinite ease-in-out;
}
.typing-dots span:nth-child(2) { animation-delay: 0.16s; }
.typing-dots span:nth-child(3) { animation-delay: 0.32s; }

/* ── Empty State Waveform ── */
.empty-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 4.5rem 2rem;
    text-align: center;
    animation: fadeSlideUp 0.5s ease both;
}

.waveform {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    height: 44px;
    margin-bottom: 1.5rem;
}

.waveform span {
    width: 5px;
    height: 12px;
    border-radius: 999px;
    background: linear-gradient(180deg, var(--accent-glow), var(--accent-2));
    animation: waveBar 1.3s ease-in-out infinite;
}
.waveform span:nth-child(1) { animation-delay: 0.00s; }
.waveform span:nth-child(2) { animation-delay: 0.14s; }
.waveform span:nth-child(3) { animation-delay: 0.28s; }
.waveform span:nth-child(4) { animation-delay: 0.42s; }
.waveform span:nth-child(5) { animation-delay: 0.24s; }
.waveform span:nth-child(6) { animation-delay: 0.10s; }
.waveform span:nth-child(7) { animation-delay: 0.34s; }

/* ── Divider ── */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 1.5rem 0 !important;
}

/* ── Transcript box ── */
.transcript-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.2rem;
    font-size: 0.8rem;
    line-height: 1.85;
    max-height: 360px;
    overflow-y: auto;
    color: var(--text-muted);
    white-space: pre-wrap;
    word-break: break-word;
}

/* ── Stale Streamlit Overrides ── */
.stProgress > div > div > div { background: var(--accent) !important; }
.stSpinner > div { border-top-color: var(--accent) !important; }
[data-testid="stMarkdownContainer"] p { color: var(--text) !important; }
label { color: var(--text-muted) !important; font-size: 0.78rem !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border-bright); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "pipeline_done": False,
    "pipeline_steps": {},
    "step_durations": {},
    "total_duration": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ─── Helpers ────────────────────────────────────────────────────────────────────
def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(seconds), 60)
    return f"{mins}m {secs:02d}s"


def format_rich_text(text: str) -> str:
    """Escape HTML safely and render simple Markdown bold + lists cleanly."""
    if not text:
        return ""
    lines = text.strip().splitlines()
    out = []
    in_ul = False
    in_ol = False

    def inline_fmt(line: str) -> str:
        safe = html.escape(line)
        return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            close_lists()
            continue

        bullet_m = re.match(r"^[-*•]\s+(.*)$", stripped)
        num_m = re.match(r"^\d+[.)]\s+(.*)$", stripped)

        if bullet_m:
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline_fmt(bullet_m.group(1))}</li>")
        elif num_m:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{inline_fmt(num_m.group(1))}</li>")
        else:
            close_lists()
            out.append(f"<p style='margin:0 0 0.5rem 0;'>{inline_fmt(stripped)}</p>")

    close_lists()
    return "\n".join(out)


def render_sidebar_steps(placeholder, steps: dict, durations: dict):
    rows = [
        '<div style="margin-top:0.25rem;">',
        '<span class="badge badge-green" style="margin-bottom:0.6rem;">Pipeline Status</span>',
    ]
    for key, icon, label, _, est in PIPELINE_STEPS:
        state = steps.get(key, "pending")
        bar_cls = "status-bar"
        dot_cls = "dot-pending"
        if state == "active":
            bar_cls += " status-bar-active"
            dot_cls = "dot-active"
            meta = f"~{est}s"
        elif state == "done":
            bar_cls += " status-bar-done"
            dot_cls = "dot-done"
            meta = fmt_duration(durations.get(key, 0.0))
        else:
            meta = f"~{est}s"

        rows.append(
            f'<div class="{bar_cls}">'
            f'  <div class="status-left">'
            f'    <div class="status-dot {dot_cls}"></div>'
            f'    <span>{icon} {html.escape(label)}</span>'
            f'  </div>'
            f'  <span class="status-time">{meta}</span>'
            f'</div>'
        )
    rows.append("</div>")
    placeholder.markdown("".join(rows), unsafe_allow_html=True)


def render_live_loader(placeholder, start_ts_ms: int, active_idx: int, steps: dict, durations: dict):
    """Browser-ticking animated loader with real-time elapsed clock & ETA."""
    steps_payload = []
    done_est = 0
    for idx, (key, icon, label, subtitle, est) in enumerate(PIPELINE_STEPS):
        state = steps.get(key, "pending")
        if state == "done":
            done_est += est
        steps_payload.append({
            "key": key,
            "icon": icon,
            "label": label,
            "subtitle": subtitle,
            "est": est,
            "state": state,
            "actual": round(durations.get(key, 0.0), 1) if state == "done" else None,
        })

    active_step = PIPELINE_STEPS[min(active_idx, len(PIPELINE_STEPS) - 1)]
    pct_start = round((done_est / TOTAL_EST_SECONDS) * 100, 1)
    pct_ceil = round(((done_est + active_step[4]) / TOTAL_EST_SECONDS) * 100, 1)
    remaining_est_after_active = sum(s[4] for i, s in enumerate(PIPELINE_STEPS) if i > active_idx)

    payload_json = json.dumps({
        "startTsMs": start_ts_ms,
        "totalEst": TOTAL_EST_SECONDS,
        "activeIdx": active_idx,
        "activeLabel": active_step[2],
        "activeSubtitle": active_step[3],
        "activeEst": active_step[4],
        "remainingAfterActive": remaining_est_after_active,
        "pctStart": pct_start,
        "pctCeil": min(97.0, pct_ceil),
        "steps": steps_payload,
    })

    loader_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    color: #ededf5;
    font-family: 'JetBrains Mono', monospace;
    overflow: hidden;
  }}
  .panel {{
    background: linear-gradient(145deg, #101019 0%, #141422 100%);
    border: 1px solid #2c2c46;
    border-radius: 16px;
    padding: 24px 26px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 20px 50px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.04);
  }}
  .panel::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #7c3aed, #06b6d4, #a78bfa, #7c3aed);
    background-size: 260% 100%;
    animation: gradMove 3s linear infinite;
  }}
  @keyframes gradMove {{
    0%   {{ background-position: 0% 0%; }}
    100% {{ background-position: 260% 0%; }}
  }}
  .top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    margin-bottom: 18px;
  }}
  .hero-left {{
    display: flex;
    align-items: center;
    gap: 16px;
  }}
  .orb-wrap {{
    position: relative;
    width: 56px;
    height: 56px;
    flex-shrink: 0;
  }}
  .ring {{
    position: absolute;
    inset: 0;
    border-radius: 50%;
    border: 3px solid transparent;
    border-top-color: #a78bfa;
    border-right-color: #06b6d4;
    animation: spin 1.1s linear infinite;
  }}
  .ring-inner {{
    position: absolute;
    inset: 8px;
    border-radius: 50%;
    border: 2px solid transparent;
    border-bottom-color: #7c3aed;
    border-left-color: #10b981;
    animation: spin 1.6s linear infinite reverse;
  }}
  .orb-core {{
    position: absolute;
    inset: 18px;
    border-radius: 50%;
    background: radial-gradient(circle, #a78bfa 0%, #7c3aed 65%, transparent 100%);
    animation: corePulse 1.5s ease-in-out infinite;
  }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
  @keyframes corePulse {{
    0%, 100% {{ transform: scale(0.85); opacity: 0.7; }}
    50%      {{ transform: scale(1.12); opacity: 1; }}
  }}
  .stage-kicker {{
    font-size: 10px;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #06b6d4;
    margin-bottom: 4px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .wave {{
    display: inline-flex;
    align-items: center;
    gap: 2px;
    height: 12px;
  }}
  .wave i {{
    display: block;
    width: 2px;
    height: 4px;
    border-radius: 2px;
    background: #06b6d4;
    animation: eq 0.9s ease-in-out infinite;
  }}
  .wave i:nth-child(2) {{ animation-delay: 0.15s; }}
  .wave i:nth-child(3) {{ animation-delay: 0.30s; }}
  .wave i:nth-child(4) {{ animation-delay: 0.45s; }}
  @keyframes eq {{
    0%, 100% {{ height: 3px; opacity: 0.5; }}
    50%      {{ height: 12px; opacity: 1; }}
  }}
  .stage-title {{
    font-family: 'Syne', sans-serif;
    font-size: 21px;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.15;
  }}
  .stage-sub {{
    font-size: 12px;
    color: #8b8bb8;
    margin-top: 3px;
  }}
  .timers {{
    display: flex;
    gap: 10px;
    flex-shrink: 0;
  }}
  .timer-box {{
    background: #0c0c14;
    border: 1px solid #26263d;
    border-radius: 10px;
    padding: 9px 14px;
    min-width: 112px;
    text-align: center;
  }}
  .timer-label {{
    font-size: 9px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #7c7ca6;
    margin-bottom: 3px;
  }}
  .timer-value {{
    font-family: 'Syne', sans-serif;
    font-size: 20px;
    font-weight: 700;
    color: #ededf5;
    font-variant-numeric: tabular-nums;
  }}
  .timer-eta {{ color: #06b6d4; }}
  .progress-wrap {{
    margin-bottom: 18px;
  }}
  .progress-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: #8b8bb8;
    margin-bottom: 6px;
  }}
  .progress-track {{
    width: 100%;
    height: 10px;
    background: #0c0c14;
    border: 1px solid #26263d;
    border-radius: 999px;
    overflow: hidden;
  }}
  .progress-fill {{
    height: 100%;
    width: 2%;
    border-radius: 999px;
    background: linear-gradient(90deg, #7c3aed 0%, #a78bfa 45%, #06b6d4 100%);
    background-size: 200% 100%;
    animation: shimmer 2s linear infinite;
    transition: width 0.35s ease;
    box-shadow: 0 0 14px rgba(124,58,237,0.55);
  }}
  @keyframes shimmer {{
    0%   {{ background-position: 0% 0%; }}
    100% {{ background-position: 200% 0%; }}
  }}
  .steps {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }}
  .step {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 10px 12px;
    border-radius: 10px;
    background: #0e0e17;
    border: 1px solid #232336;
    font-size: 12px;
    color: #6f6f99;
    transition: all 0.25s ease;
  }}
  .step-active {{
    border-color: rgba(167,139,250,0.75);
    background: rgba(124,58,237,0.14);
    color: #ffffff;
    box-shadow: 0 0 20px rgba(124,58,237,0.2);
  }}
  .step-done {{
    border-color: rgba(16,185,129,0.4);
    background: rgba(16,185,129,0.08);
    color: #d8f8eb;
  }}
  .step-left {{
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
  }}
  .step-badge {{
    width: 18px;
    height: 18px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 10px;
    flex-shrink: 0;
  }}
  .b-pending {{ border: 1.5px solid #3a3a5c; }}
  .b-active  {{
    border: 2px solid rgba(167,139,250,0.3);
    border-top-color: #a78bfa;
    animation: spin 0.9s linear infinite;
  }}
  .b-done {{
    background: #10b981;
    color: #062118;
    font-weight: 800;
  }}
  .step-time {{
    font-size: 11px;
    color: #7c7ca6;
    white-space: nowrap;
  }}
  .step-done .step-time {{ color: #10b981; }}
  .step-active .step-time {{ color: #a78bfa; }}
  .tip {{
    margin-top: 14px;
    font-size: 11px;
    color: #7e7eaa;
    display: flex;
    align-items: center;
    gap: 6px;
  }}
</style>
</head>
<body>
  <div class="panel">
    <div class="top">
      <div class="hero-left">
        <div class="orb-wrap">
          <div class="ring"></div>
          <div class="ring-inner"></div>
          <div class="orb-core"></div>
        </div>
        <div>
          <div class="stage-kicker">
            <span class="wave"><i></i><i></i><i></i><i></i></span>
            STEP {active_idx + 1} OF {len(PIPELINE_STEPS)} · PROCESSING
          </div>
          <div class="stage-title">{html.escape(active_step[1])} {html.escape(active_step[2])}</div>
          <div class="stage-sub">{html.escape(active_step[3])}…</div>
        </div>
      </div>
      <div class="timers">
        <div class="timer-box">
          <div class="timer-label">Elapsed</div>
          <div class="timer-value" id="elapsed">00:00</div>
        </div>
        <div class="timer-box">
          <div class="timer-label">Est. Wait</div>
          <div class="timer-value timer-eta" id="eta">~01:26</div>
        </div>
      </div>
    </div>

    <div class="progress-wrap">
      <div class="progress-meta">
        <span id="pctLabel">Progress</span>
        <span id="pctText">0%</span>
      </div>
      <div class="progress-track">
        <div class="progress-fill" id="progressFill"></div>
      </div>
    </div>

    <div class="steps" id="stepsGrid"></div>
    <div class="tip">⏳ Typical total wait: 60–90s depending on video length (Whisper runs locally on CPU).</div>
  </div>

<script>
  const cfg = {payload_json};
  const stepMountedAt = Date.now();

  function fmtMMSS(sec) {{
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return String(m).padStart(2, '0') + ':' + String(r).padStart(2, '0');
  }}

  const grid = document.getElementById('stepsGrid');
  grid.innerHTML = cfg.steps.map(st => {{
    const cls = st.state === 'done' ? 'step step-done' : (st.state === 'active' ? 'step step-active' : 'step');
    const badge = st.state === 'done'
      ? '<span class="step-badge b-done">✓</span>'
      : (st.state === 'active' ? '<span class="step-badge b-active"></span>' : '<span class="step-badge b-pending"></span>');
    const t = st.state === 'done' ? (st.actual + 's') : ('~' + st.est + 's');
    return `<div class="${{cls}}"><div class="step-left">${{badge}}<span>${{st.icon}} ${{st.label}}</span></div><span class="step-time">${{t}}</span></div>`;
  }}).join('');

  function tick() {{
    const totalElapsed = Math.max(0, (Date.now() - cfg.startTsMs) / 1000);
    const stepElapsed = Math.max(0, (Date.now() - stepMountedAt) / 1000);

    document.getElementById('elapsed').textContent = fmtMMSS(totalElapsed);

    // Smooth asymptotic progress within the current step's range
    const ratio = 1 - Math.exp(-stepElapsed / Math.max(4, cfg.activeEst * 0.55));
    const pct = Math.min(98, cfg.pctStart + (cfg.pctCeil - cfg.pctStart) * ratio);
    document.getElementById('progressFill').style.width = pct.toFixed(1) + '%';
    document.getElementById('pctText').textContent = Math.round(pct) + '%';

    const remInActive = Math.max(1, cfg.activeEst - stepElapsed);
    const eta = remInActive + cfg.remainingAfterActive;
    const etaEl = document.getElementById('eta');
    if (stepElapsed > cfg.activeEst * 1.4 && cfg.remainingAfterActive === 0) {{
      etaEl.textContent = 'Almost…';
    }} else if (stepElapsed > cfg.activeEst * 1.4) {{
      etaEl.textContent = '~' + fmtMMSS(cfg.remainingAfterActive + 5);
    }} else {{
      etaEl.textContent = '~' + fmtMMSS(eta);
    }}
  }}

  tick();
  setInterval(tick, 250);
</script>
</body>
</html>
"""
    with placeholder.container():
        components.html(loader_html, height=345, scrolling=False)


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:1.65rem">🎬 AI<br>Video</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Meeting Intelligence</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<span class="badge badge-purple">Input</span>', unsafe_allow_html=True)
    source = st.text_input(
        "YouTube URL or Local File Path",
        placeholder="https://youtube.com/watch?v=... or C:/path/to/file.mp4",
    )
    uploaded_file = st.file_uploader(
        "Or Upload Audio / Video File",
        type=["mp3", "wav", "m4a", "mp4", "mkv", "webm", "ogg", "flac"],
        help="Recommended for cloud deployments where YouTube may block datacenter IPs.",
    )
    language = st.selectbox("Language", ["english", "hinglish"], index=0)
    run_btn = st.button("⚡  Analyse", use_container_width=True)

    st.markdown("---")
    sidebar_status_placeholder = st.empty()
    if st.session_state.pipeline_done:
        render_sidebar_steps(
            sidebar_status_placeholder,
            st.session_state.pipeline_steps,
            st.session_state.step_durations,
        )
    else:
        sidebar_status_placeholder.markdown(
            f'<div style="font-size:0.74rem;color:var(--text-muted);line-height:1.65;">'
            f'<span class="badge badge-cyan" style="margin-bottom:0.5rem;">Est. Time</span><br>'
            f'Typical run takes <strong>~60–90s</strong> depending on audio length.'
            f'</div>',
            unsafe_allow_html=True,
        )

# ─── Main Header ────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="hero-wrap">'
    '  <div class="hero-title">AI Video Assistant</div>'
    '  <div class="hero-sub">Transcribe · Summarise · Extract · Chat with your meetings</div>'
    '</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ─── Run Pipeline ───────────────────────────────────────────────────────────────
if run_btn:
    if not source.strip() and uploaded_file is None:
        st.error("Please enter a YouTube URL, file path, or upload an audio/video file.")
    else:
        st.session_state.pipeline_done = False
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {k: "pending" for k, *_ in PIPELINE_STEPS}
        st.session_state.step_durations = {}
        st.session_state.total_duration = None

        loader_placeholder = st.empty()
        pipeline_start = time.time()
        start_ts_ms = int(pipeline_start * 1000)

        def begin_step(idx: int):
            key = PIPELINE_STEPS[idx][0]
            st.session_state.pipeline_steps[key] = "active"
            render_sidebar_steps(
                sidebar_status_placeholder,
                st.session_state.pipeline_steps,
                st.session_state.step_durations,
            )
            render_live_loader(
                loader_placeholder,
                start_ts_ms,
                idx,
                st.session_state.pipeline_steps,
                st.session_state.step_durations,
            )
            return time.time()

        def finish_step(idx: int, step_t0: float):
            key = PIPELINE_STEPS[idx][0]
            st.session_state.pipeline_steps[key] = "done"
            st.session_state.step_durations[key] = round(time.time() - step_t0, 2)
            render_sidebar_steps(
                sidebar_status_placeholder,
                st.session_state.pipeline_steps,
                st.session_state.step_durations,
            )

        try:
            t0 = begin_step(0)
            if uploaded_file is not None:
                os.makedirs("downloades", exist_ok=True)
                suffix = Path(uploaded_file.name).suffix or ".mp3"
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=suffix, dir="downloades"
                ) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    effective_source = tmp.name
            else:
                effective_source = source.strip()
            chunks = process_input(effective_source)
            finish_step(0, t0)

            t0 = begin_step(1)
            transcript = transcribe_all(chunks, language)
            finish_step(1, t0)

            # Run combined Gemini analysis and RAG vector indexing in parallel
            t_parallel = time.time()
            st.session_state.pipeline_steps["analyze"] = "active"
            st.session_state.pipeline_steps["rag"] = "active"
            render_sidebar_steps(
                sidebar_status_placeholder,
                st.session_state.pipeline_steps,
                st.session_state.step_durations,
            )
            render_live_loader(
                loader_placeholder,
                start_ts_ms,
                2,
                st.session_state.pipeline_steps,
                st.session_state.step_durations,
            )

            analysis = None
            rag_chain = None
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = {
                    pool.submit(analyze_transcript, transcript): ("analyze", 2),
                    pool.submit(build_rag_chain, transcript): ("rag", 3),
                }
                for future in as_completed(futures):
                    step_key, step_idx = futures[future]
                    val = future.result()
                    if step_key == "analyze":
                        analysis = val
                    else:
                        rag_chain = val
                    finish_step(step_idx, t_parallel)
                    next_idx = 3 if step_key == "analyze" else 2
                    if st.session_state.pipeline_steps.get(PIPELINE_STEPS[next_idx][0]) == "active":
                        render_live_loader(
                            loader_placeholder,
                            start_ts_ms,
                            next_idx,
                            st.session_state.pipeline_steps,
                            st.session_state.step_durations,
                        )

            title = analysis["title"]
            summary = analysis["summary"]
            action_items = analysis["action_items"]
            decisions = analysis["key_decisions"]
            questions = analysis["open_questions"]

            total_dur = round(time.time() - pipeline_start, 2)
            st.session_state.total_duration = total_dur
            st.session_state.result = {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
                "chunks_count": len(chunks),
                "language": language,
            }
            st.session_state.pipeline_done = True
            loader_placeholder.success(f"Analysis complete in {fmt_duration(total_dur)}!")
            st.balloons()
            time.sleep(0.9)
            loader_placeholder.empty()
            st.rerun()

        except Exception as e:
            for k, *_ in PIPELINE_STEPS:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            render_sidebar_steps(
                sidebar_status_placeholder,
                st.session_state.pipeline_steps,
                st.session_state.step_durations,
            )
            loader_placeholder.error(f"Error: {e}")

# ─── Results View ───────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result
    word_count = len(r["transcript"].split())
    total_dur = st.session_state.total_duration or sum(st.session_state.step_durations.values())

    # Stats strip
    st.markdown(f"""
    <div class="stats-row">
        <div class="stat-pill">
            <div class="stat-label">Total Time</div>
            <div class="stat-value stat-green">{fmt_duration(total_dur)}</div>
        </div>
        <div class="stat-pill">
            <div class="stat-label">Transcript Words</div>
            <div class="stat-value stat-accent">{word_count:,}</div>
        </div>
        <div class="stat-pill">
            <div class="stat-label">Audio Chunks</div>
            <div class="stat-value">{r.get('chunks_count', '—')}</div>
        </div>
        <div class="stat-pill">
            <div class="stat-label">Language</div>
            <div class="stat-value">{html.escape(r.get('language', 'english').upper())}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Title banner + export buttons
    title_col, dl_col1, dl_col2 = st.columns([6, 1.3, 1.3], gap="small")
    with title_col:
        st.markdown(f"""
        <div class="card card-d1" style="margin-bottom:0.75rem;">
            <div class="card-title">📌 Session Title</div>
            <div style="font-family:'Syne',sans-serif;font-size:1.45rem;font-weight:700;color:var(--text)">
                {html.escape(r['title'])}
            </div>
        </div>""", unsafe_allow_html=True)

    report_md = (
        f"# {r['title']}\n\n"
        f"## Summary\n{r['summary']}\n\n"
        f"## Action Items\n{r['action_items']}\n\n"
        f"## Key Decisions\n{r['key_decisions']}\n\n"
        f"## Open Questions\n{r['open_questions']}\n"
    )
    with dl_col1:
        st.download_button(
            "⬇ Report",
            data=report_md,
            file_name="meeting_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            "⬇ Transcript",
            data=r["transcript"],
            file_name="transcript.txt",
            mime="text/plain",
            use_container_width=True,
        )

    # Optional timing breakdown
    if st.session_state.step_durations:
        with st.expander("⏱️ Processing Time Breakdown", expanded=False):
            max_dur = max(st.session_state.step_durations.values()) or 1.0
            rows_html = []
            for key, icon, label, _, _ in PIPELINE_STEPS:
                d = st.session_state.step_durations.get(key, 0.0)
                pct = max(3, int((d / max_dur) * 100))
                rows_html.append(
                    f'<div class="timing-row">'
                    f'  <span>{icon} {html.escape(label)}</span>'
                    f'  <div class="timing-track"><div class="timing-fill" style="width:{pct}%"></div></div>'
                    f'  <span style="text-align:right;color:var(--accent-2);">{fmt_duration(d)}</span>'
                    f'</div>'
                )
            st.markdown("".join(rows_html), unsafe_allow_html=True)

    # Top row: summary + transcript
    col1, col2 = st.columns([3, 2], gap="medium")
    with col1:
        st.markdown(f"""
        <div class="card card-d2">
            <div class="card-title">📋 Summary</div>
            <div class="card-content">{format_rich_text(r['summary'])}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        with st.expander("📝 Full Transcript", expanded=True):
            st.markdown(
                f'<div class="transcript-box">{html.escape(r["transcript"])}</div>',
                unsafe_allow_html=True,
            )

    # Second row: action items | decisions | questions
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(f"""
        <div class="card card-d3">
            <div class="card-title">✅ Action Items</div>
            <div class="card-content">{format_rich_text(r['action_items'])}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="card card-d3">
            <div class="card-title">🔑 Key Decisions</div>
            <div class="card-content">{format_rich_text(r['key_decisions'])}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="card card-d4">
            <div class="card-title">❓ Open Questions</div>
            <div class="card-content">{format_rich_text(r['open_questions'])}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── RAG Chat ──────────────────────────────────────────────────────────────
    st.markdown(
        '<div style="font-family:\'Syne\',sans-serif;font-size:1.25rem;font-weight:700;margin-bottom:0.85rem;">'
        '💬 Chat with your Meeting</div>',
        unsafe_allow_html=True,
    )

    chat_placeholder = st.empty()

    def render_chat(is_thinking: bool = False):
        if st.session_state.chat_history or is_thinking:
            chat_html = '<div class="chat-container">'
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    chat_html += (
                        f'<div class="chat-msg" style="align-items:flex-end">'
                        f'  <span class="chat-label user-label">You</span>'
                        f'  <div class="chat-bubble user-bubble">{html.escape(msg["content"])}</div>'
                        f'</div>'
                    )
                else:
                    chat_html += (
                        f'<div class="chat-msg" style="align-items:flex-start">'
                        f'  <span class="chat-label bot-label">🤖 Assistant</span>'
                        f'  <div class="chat-bubble bot-bubble">{format_rich_text(msg["content"])}</div>'
                        f'</div>'
                    )
            if is_thinking:
                chat_html += (
                    '<div class="chat-msg" style="align-items:flex-start">'
                    '  <span class="chat-label bot-label">🤖 Assistant · Thinking…</span>'
                    '  <div class="typing-dots"><span></span><span></span><span></span></div>'
                    '</div>'
                )
            chat_html += '</div>'
            chat_placeholder.markdown(chat_html, unsafe_allow_html=True)
        else:
            chat_placeholder.markdown(
                '<div class="card" style="text-align:center;padding:2rem">'
                '  <div style="font-size:2rem;margin-bottom:0.45rem">💬</div>'
                '  <div style="color:var(--text-muted);font-size:0.84rem">Ask anything about your meeting transcript — press Enter or click Send.</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    render_chat(is_thinking=False)

    with st.form("chat_form", clear_on_submit=True):
        chat_col1, chat_col2 = st.columns([5, 1], gap="small")
        with chat_col1:
            user_input = st.text_input(
                "Your question",
                placeholder="What were the main decisions made?",
                label_visibility="collapsed",
            )
        with chat_col2:
            send_btn = st.form_submit_button("Send →", use_container_width=True)

    if send_btn and user_input.strip():
        q = user_input.strip()
        st.session_state.chat_history.append({"role": "user", "content": q})
        render_chat(is_thinking=True)
        answer = ask_question(r["rag_chain"], q)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat", type="secondary"):
            st.session_state.chat_history = []
            st.rerun()

else:
    # Empty state with animated waveform
    st.markdown("""
    <div class="empty-wrap">
        <div class="waveform">
            <span></span><span></span><span></span><span></span><span></span><span></span><span></span>
        </div>
        <div style="font-family:'Syne',sans-serif;font-size:1.6rem;font-weight:800;color:var(--text);margin-bottom:0.6rem">
            Ready to Analyse
        </div>
        <div style="color:var(--text-muted);font-size:0.85rem;max-width:430px;line-height:1.75">
            Paste a YouTube URL or local file path in the sidebar, choose your language, and hit <strong>Analyse</strong>. You'll get live step-by-step progress, an elapsed timer, and estimated wait time.
        </div>
        <div style="margin-top:2rem;display:flex;gap:0.75rem;flex-wrap:wrap;justify-content:center">
            <span class="badge badge-purple">Live Progress</span>
            <span class="badge badge-cyan">Transcription</span>
            <span class="badge badge-green">RAG Chat</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
