"""AmanForge.ai — Minimal, Structured Autonomous Agent Factory & QA Studio."""

from __future__ import annotations

import base64
import contextlib
import datetime as dt
import hmac
import html
import json
import os
import re
import shutil
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import streamlit as st

from forgeai.config import ForgeConfig
from forgeai.llm.client import LLMClient
from forgeai.models import AgentDefinition
from forgeai.pipeline import run_forge_pipeline
from forgeai.runner.agent_runner import AgentRunner


st.set_page_config(
    page_title="AmanForge.ai — Autonomous Agent Factory",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent


def _has_secrets_available() -> bool:
    """Check if Streamlit secrets exist without triggering Streamlit's missing-secrets UI banner."""
    if getattr(st.secrets, "_secrets", None):
        return True
    candidates = [ROOT / ".streamlit" / "secrets.toml", Path.home() / ".streamlit" / "secrets.toml"]
    try:
        from streamlit import config as st_config

        for p in st_config.get_option("secrets.files") or []:
            candidates.append(Path(str(p)))
    except Exception:
        pass
    return any(p.exists() for p in candidates) or Path("/mount/src").exists()


def _read_secret_or_env(key: str, default: str = "") -> str:
    if _has_secrets_available():
        try:
            if key in st.secrets:
                return str(st.secrets[key])
        except Exception:
            pass
    return os.environ.get(key, default)


def _get_access_pin() -> str:
    return _read_secret_or_env("APP_ACCESS_PIN", "").strip()


def _is_cloud_isolated() -> bool:
    """Isolate runs per visitor when hosted on Streamlit Cloud or protected by APP_ACCESS_PIN."""
    return bool(_get_access_pin()) or Path("/mount/src").exists()


def _sync_secrets_and_session() -> None:
    """Populate per-session defaults cleanly without leaking global secrets across visitors."""
    if "user_session_id" not in st.session_state:
        if _is_cloud_isolated():
            q_sid = str(st.query_params.get("sid", "")).strip()
            if re.fullmatch(r"[a-zA-Z0-9_-]{6,32}", q_sid):
                st.session_state.user_session_id = q_sid
            else:
                new_sid = uuid.uuid4().hex[:10]
                st.session_state.user_session_id = new_sid
                st.query_params["sid"] = new_sid
        else:
            st.session_state.user_session_id = "local"
    if "pin_unlocked" not in st.session_state:
        st.session_state.pin_unlocked = False

    for k in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_JUDGE_MODEL"):
        val = _read_secret_or_env(k)
        if val and not os.environ.get(k):
            os.environ[k] = val

    pin_required = bool(_get_access_pin())
    if not pin_required:
        cloud_key = _read_secret_or_env("LLM_API_KEY")
        if cloud_key and not os.environ.get("LLM_API_KEY"):
            os.environ["LLM_API_KEY"] = cloud_key

    if "settings" not in st.session_state:
        cfg = ForgeConfig()
        st.session_state.settings = {
            "provider": _read_secret_or_env("LLM_PROVIDER", cfg.provider),
            "base_url": _read_secret_or_env("LLM_BASE_URL", cfg.base_url),
            # Never prefill cloud secret into session input when APP_ACCESS_PIN is active
            "api_key": "" if pin_required else _read_secret_or_env("LLM_API_KEY", cfg.api_key),
            "model": _read_secret_or_env("LLM_MODEL", cfg.model),
            "judge_model": _read_secret_or_env("LLM_JUDGE_MODEL", cfg.effective_judge_model()),
            "temperature": cfg.temperature,
            "max_iterations": cfg.max_iterations,
            "token_budget": cfg.token_budget,
            "time_budget_sec": cfg.time_budget_sec,
        }


_sync_secrets_and_session()

if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Home"


def _effective_api_key() -> str:
    user_key = st.session_state.settings.get("api_key", "").strip()
    if user_key:
        return user_key
    pin = _get_access_pin()
    if not pin:
        return _read_secret_or_env("LLM_API_KEY", "")
    if st.session_state.get("pin_unlocked"):
        return _read_secret_or_env("LLM_API_KEY", "")
    return ""


def _active_config() -> ForgeConfig:
    s = st.session_state.settings
    return ForgeConfig(
        provider=s["provider"],
        base_url=s["base_url"],
        api_key=_effective_api_key(),
        model=s["model"],
        judge_model=s["judge_model"],
        temperature=float(s["temperature"]),
        max_iterations=int(s["max_iterations"]),
        token_budget=int(s["token_budget"]),
        time_budget_sec=int(s["time_budget_sec"]),
    )


# ------------------------------------------------------------------
# Minimal Clean Light-Mode SaaS CSS (No AI Slop)
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #111827;
        background-color: #FFFFFF;
    }

    /* Hide Streamlit chrome clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}

    /* Minimal Left Panel matching reference */
    [data-testid="stSidebar"] {
        background-color: #F4F5F7;
        border-right: 1px solid #E5E7EB;
        padding-top: 0.75rem;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }
    .af-side-brand {
        font-size: 1.05rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.02em;
        padding: 0.35rem 0.65rem 0.85rem 0.65rem;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    .af-side-dot {
        width: 22px;
        height: 22px;
        border-radius: 7px;
        background: linear-gradient(135deg, #6D28D9 0%, #4F46E5 100%);
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.75rem;
        font-weight: 700;
    }

    /* Sidebar nav buttons — crisp left-aligned icons & labels */
    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        text-align: left !important;
        gap: 0.65rem !important;
        border-radius: 12px !important;
        padding: 0.62rem 0.95rem !important;
        font-size: 0.93rem !important;
        font-weight: 500 !important;
        border: 1px solid transparent !important;
        background: transparent !important;
        color: #4B5563 !important;
        box-shadow: none !important;
        transition: all 0.15s ease;
    }
    [data-testid="stSidebar"] .stButton > button > div {
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        width: auto !important;
    }
    [data-testid="stSidebar"] .stButton > button p {
        margin: 0 !important;
        line-height: 1.2 !important;
    }
    [data-testid="stSidebar"] .stButton > button::before {
        content: "";
        display: inline-block;
        width: 18px;
        height: 18px;
        flex-shrink: 0;
        background-color: transparent;
        background-size: contain;
        background-repeat: no-repeat;
        background-position: center;
        opacity: 0.78;
        transition: opacity 0.15s ease;
    }
    [data-testid="stSidebar"] .stButton > button:hover::before,
    [data-testid="stSidebar"] .stButton > button[kind="primary"]::before {
        opacity: 1;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(255, 255, 255, 0.72) !important;
        color: #111827 !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: #FFFFFF !important;
        color: #111827 !important;
        font-weight: 600 !important;
        border: 1px solid #E5E7EB !important;
        box-shadow: 0 2px 8px rgba(17, 24, 39, 0.06) !important;
    }

    /* Main primary buttons */
    .stMain .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6D28D9 0%, #4F46E5 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.52rem 1.15rem !important;
        box-shadow: 0 4px 14px rgba(109, 40, 217, 0.22) !important;
    }
    .stMain .stButton > button[kind="secondary"] {
        background: #FFFFFF !important;
        color: #111827 !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
    }
    .stMain .stButton > button[kind="secondary"]:hover {
        border-color: #C4B5FD !important;
        background: #FAFAFF !important;
    }

    /* Home Page: Clean airy light canvas + dynamic cycling word (no extra navbar) */
    .af-home-stage {
        position: relative;
        border-radius: 24px;
        padding: 4.25rem 2rem 3.75rem 2rem;
        background:
            radial-gradient(ellipse 65% 55% at 15% 0%, rgba(167, 139, 250, 0.26) 0%, rgba(255, 255, 255, 0) 70%),
            radial-gradient(ellipse 65% 55% at 85% 0%, rgba(129, 140, 248, 0.24) 0%, rgba(255, 255, 255, 0) 70%),
            #FFFFFF;
        border: 1px solid #EFEFF4;
        margin-bottom: 1.4rem;
    }
    .af-home-center {
        text-align: center;
        max-width: 720px;
        margin: 0 auto;
    }
    .af-pill {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 500;
        color: #4B5563;
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 999px;
        padding: 0.3rem 0.9rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.03);
    }
    .af-hero-h1 {
        font-size: clamp(2.1rem, 4.2vw, 3.35rem);
        font-weight: 800;
        line-height: 1.12;
        letter-spacing: -0.035em;
        color: #0F172A;
        margin: 0;
    }
    .af-dynamic-line {
        font-size: clamp(2.1rem, 4.2vw, 3.35rem);
        font-weight: 800;
        line-height: 1.18;
        letter-spacing: -0.035em;
        color: #0F172A;
        margin-top: 0.1rem;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.55rem;
        flex-wrap: wrap;
    }
    .af-word-rotator {
        position: relative;
        display: inline-block;
        min-width: 210px;
        height: 1.2em;
        text-align: left;
        vertical-align: bottom;
        overflow: hidden;
    }
    .af-word-rotator span {
        position: absolute;
        left: 0;
        top: 0;
        opacity: 0;
        background: linear-gradient(90deg, #6D28D9 0%, #4F46E5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        border-right: 3px solid #7C3AED;
        padding-right: 4px;
        animation: afRotateWord 17.5s infinite;
    }
    .af-word-rotator span:nth-child(1) { animation-delay: 0s; }
    .af-word-rotator span:nth-child(2) { animation-delay: 3.5s; }
    .af-word-rotator span:nth-child(3) { animation-delay: 7.0s; }
    .af-word-rotator span:nth-child(4) { animation-delay: 10.5s; }
    .af-word-rotator span:nth-child(5) { animation-delay: 14.0s; }

    @keyframes afRotateWord {
        0% { opacity: 0; transform: translateY(14px); }
        4% { opacity: 1; transform: translateY(0px); }
        18% { opacity: 1; transform: translateY(0px); }
        22% { opacity: 0; transform: translateY(-14px); }
        100% { opacity: 0; transform: translateY(-14px); }
    }

    .af-home-sub {
        color: #4B5563;
        font-size: 1.02rem;
        line-height: 1.6;
        margin: 1.25rem auto 0 auto;
        max-width: 560px;
    }

    /* Clean cards & metrics */
    .af-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 1px 4px rgba(17, 24, 39, 0.03);
    }
    .af-kpi-label {
        font-size: 0.78rem;
        font-weight: 500;
        color: #6B7280;
        margin-bottom: 0.25rem;
    }
    .af-kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.02em;
    }

    /* Smooth horizontal scroll bar for Builds / Recent Models */
    .af-scroll-row {
        display: flex;
        gap: 0.65rem;
        overflow-x: auto;
        padding: 0.35rem 0.15rem 0.65rem 0.15rem;
        scrollbar-width: thin;
        scrollbar-color: #D1D5DB transparent;
    }
    .af-scroll-row::-webkit-scrollbar { height: 6px; }
    .af-scroll-row::-webkit-scrollbar-thumb { background: #D1D5DB; border-radius: 999px; }

    /* Minimal tables */
    .af-table-wrap {
        overflow-x: auto;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        background: #FFFFFF;
        margin: 0.5rem 0 1rem 0;
    }
    table.af-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.85rem;
    }
    table.af-table thead tr {
        background: #F9FAFB;
        color: #374151;
        text-align: left;
    }
    table.af-table th {
        padding: 0.65rem 0.85rem;
        font-weight: 600;
        border-bottom: 1px solid #E5E7EB;
        white-space: nowrap;
    }
    table.af-table td {
        padding: 0.6rem 0.85rem;
        border-bottom: 1px solid #F3F4F6;
        color: #111827;
    }
    .af-win-pill {
        background: #EEF2FF;
        color: #4F46E5;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
    }

    /* Chat Dynamic Ambient Lighting (Default Home Light Palette) */
    .af-chat-ambient {
        border-radius: 20px;
        padding: 1.4rem 1.6rem;
        border: 1px solid #ECECF4;
        background:
            radial-gradient(circle at 20% 0%, rgba(167, 139, 250, 0.16) 0%, rgba(255, 255, 255, 0) 55%),
            radial-gradient(circle at 80% 0%, rgba(129, 140, 248, 0.14) 0%, rgba(255, 255, 255, 0) 55%),
            #FFFFFF;
        animation: afAmbientBreath 7s ease-in-out infinite alternate;
        margin-bottom: 1rem;
    }
    @keyframes afAmbientBreath {
        0% { box-shadow: 0 4px 24px rgba(109, 40, 217, 0.06); }
        100% { box-shadow: 0 8px 34px rgba(79, 70, 229, 0.13); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Helpers: Discover All Builds & Render Minimal Tables / SVG Charts
# ------------------------------------------------------------------
def _load_json(path: Path) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _discover_builds(session_id: str) -> list[dict[str, Any]]:
    """Collect committed demos + ONLY this browser session's custom builds."""
    builds: list[dict[str, Any]] = []
    candidate_dirs: list[tuple[str, Path, bool]] = []

    demos_root = ROOT / "demos"
    if demos_root.exists():
        for d in sorted(demos_root.iterdir()):
            art = d / "artifacts"
            if (art / "agent_definition.json").exists():
                candidate_dirs.append((d.name.replace("_", " ").title(), art, True))

    runs_root = (ROOT / "runs" / session_id) if _is_cloud_isolated() else (ROOT / "runs")
    if runs_root.exists():
        for p in sorted(runs_root.rglob("agent_definition.json")):
            candidate_dirs.append((p.parent.name.replace("_", " ").title(), p.parent, False))

    for label, art_dir, is_demo in candidate_dirs:
        ad_path = art_dir / "agent_definition.json"
        ad = _load_json(ad_path) or {}
        scorecard = _load_json(art_dir / "scorecard.json") or []
        req = _load_json(art_dir / "requirements.json") or {}
        best_sc = max(scorecard, key=lambda s: (s["pass_rate"], s["avg_groundedness"])) if scorecard else {}

        raw_ts = ad.get("created_at") or ""
        try:
            created_dt = dt.datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        except Exception:
            created_dt = dt.datetime.fromtimestamp(ad_path.stat().st_mtime, tz=dt.timezone.utc)

        builds.append(
            {
                "id": ad.get("agent_id", art_dir.name),
                "name": ad.get("name", label),
                "folder_label": label,
                "artifacts_dir": art_dir,
                "agent_path": ad_path,
                "is_demo": is_demo,
                "created_dt": created_dt,
                "date_str": created_dt.strftime("%Y-%m-%d"),
                "month_str": created_dt.strftime("%Y-%m"),
                "year_str": created_dt.strftime("%Y"),
                "tools": ad.get("tools") or [],
                "pass_rate": best_sc.get("pass_rate", 0.0),
                "passed_cases": best_sc.get("passed_cases", 0),
                "total_cases": best_sc.get("total_cases", 0),
                "groundedness": best_sc.get("avg_groundedness", 0.0),
                "groundability": req.get("groundability", {}).get("overall_status", "N/A"),
            }
        )

    builds.sort(key=lambda b: b["created_dt"], reverse=True)
    return builds


def _render_styled_table(rows: list[dict[str, Any]], drop_cols: set[str] | None = None) -> None:
    if not rows:
        return
    drop = drop_cols or set()
    cols = [k for k in rows[0].keys() if k not in drop]
    ths = "".join(f"<th>{html.escape(c.replace('_', ' ').title())}</th>" for c in cols)
    trs = []
    for r in rows:
        tds = []
        for c in cols:
            v = r.get(c, "")
            if c == "selected" and v is True:
                cell = '<span class="af-win-pill">Winner</span>'
            elif c == "selected" and v is False:
                cell = "—"
            elif isinstance(v, float):
                cell = f"{v:.1%}" if any(k in c for k in ("rate", "accuracy")) else f"{v:.2f}"
            else:
                cell = html.escape(str(v))
            tds.append(f"<td>{cell}</td>")
        trs.append("<tr>" + "".join(tds) + "</tr>")
    st.markdown(
        f'<div class="af-table-wrap"><table class="af-table"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def _render_builds_svg_chart(counts: list[tuple[str, int]], granularity: str) -> None:
    """Clean, zero-dependency SVG bar chart for builds by Date / Month / Year."""
    if not counts:
        st.info("No build timestamps found yet.")
        return

    w, h = 760, 230
    pad_l, pad_r, pad_t, pad_b = 42, 20, 24, 38
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_val = max(v for _, v in counts) or 1
    n = len(counts)
    slot_w = plot_w / max(1, n)
    bar_w = min(46, max(18, slot_w * 0.52))

    svg_parts = [
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;background:#FFFFFF;border:1px solid #E5E7EB;border-radius:14px;">',
        f'<text x="{pad_l}" y="16" font-size="11" font-weight="600" fill="#4B5563">Builds by {html.escape(granularity)}</text>',
    ]
    # Horizontal gridlines
    for step in range(max_val + 1):
        if max_val > 5 and step % max(1, max_val // 4) != 0 and step != max_val:
            continue
        y = pad_t + plot_h - (step / max_val) * plot_h
        svg_parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#F3F4F6" stroke-width="1"/>')
        svg_parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#9CA3AF">{step}</text>')

    for idx, (label, val) in enumerate(counts):
        cx = pad_l + idx * slot_w + slot_w / 2
        bh = (val / max_val) * plot_h
        bx = cx - bar_w / 2
        by = pad_t + plot_h - bh
        svg_parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="6" fill="url(#afBarGrad)"/>'
        )
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#111827">{val}</text>'
        )
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{h - 14}" text-anchor="middle" font-size="10.5" fill="#6B7280">{html.escape(label)}</text>'
        )

    svg_parts.insert(
        1,
        '<defs><linearGradient id="afBarGrad" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#6D28D9"/><stop offset="100%" stop-color="#818CF8"/>'
        "</linearGradient></defs>",
    )
    svg_parts.append("</svg>")
    st.markdown("".join(svg_parts), unsafe_allow_html=True)


@st.cache_resource
def _get_job_store() -> dict[str, Any]:
    return {}


def _start_background_build(
    session_id: str,
    brief: str,
    docs_dir: str,
    out_dir: str,
    cfg: ForgeConfig,
    preset_answers: list[str] | None,
    use_tournament: bool,
    eval_cnt: int,
) -> None:
    store = _get_job_store()
    log_path = Path(out_dir) / "build.log"
    job: dict[str, Any] = {
        "status": "running",
        "out_dir": out_dir,
        "log_path": str(log_path),
        "started_at": time.time(),
        "agent_id": None,
        "agent_name": None,
        "error": None,
        "blocked_reason": None,
    }
    store[session_id] = job

    def _worker() -> None:
        try:
            with open(log_path, "w", encoding="utf-8", buffering=1) as log_f:
                with contextlib.redirect_stdout(log_f), contextlib.redirect_stderr(log_f):
                    result = run_forge_pipeline(
                        brief=brief,
                        docs_dir=docs_dir,
                        output_dir=out_dir,
                        config=cfg,
                        unattended=True,
                        preset_answers=preset_answers,
                        run_tournament=use_tournament,
                        eval_target_count=eval_cnt,
                    )
            if result.blocked_by_groundability:
                job["status"] = "blocked"
                job["blocked_reason"] = result.requirements.groundability.blocking_reason
            else:
                job["status"] = "complete"
                job["agent_id"] = result.agent_def.agent_id
                job["agent_name"] = result.agent_def.name
        except Exception as exc:
            job["status"] = "error"
            job["error"] = str(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


@st.cache_resource
def _load_agent_assets(agent_path_str: str) -> tuple[AgentDefinition, list[Any], str]:
    """Cache only parsed agent definition and documents (never LLMClient budget timers or API keys)."""
    base = AgentRunner.from_file(agent_path_str, llm=LLMClient(ForgeConfig(provider="ollama")))
    return base.agent_def, base.docs, base.docs_dir


def _get_runner(agent_path_str: str, provider: str, base_url: str, api_key: str, model: str, judge_model: str) -> AgentRunner:
    agent_def, docs, docs_dir = _load_agent_assets(agent_path_str)
    cfg = ForgeConfig(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        model=model,
        judge_model=judge_model,
        token_budget=0,
        time_budget_sec=0,
    )
    return AgentRunner(
        agent_def=agent_def,
        llm=LLMClient(cfg),
        docs=docs,
        docs_dir_override=docs_dir,
    )


# ------------------------------------------------------------------
# Left Panel Navigation (Custom SVG Icons matching attached assets)
# ------------------------------------------------------------------
def _svg_data_uri(svg: str) -> str:
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


ICON_SVGS = {
    "Home": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="#1F2937"><path d="M12 3.1 2.4 11.4a1 1 0 0 0 .65 1.76H5v6.84A1 1 0 0 0 6 21h3.8a.7.7 0 0 0 .7-.7v-4.8h3v4.8a.7.7 0 0 0 .7.7H18a1 1 0 0 0 1-1v-6.84h1.95a1 1 0 0 0 .65-1.76L12 3.1z"/></svg>',
    "Dashboard": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#1F2937" stroke-width="2" stroke-linejoin="round"><rect x="3" y="3" width="7.5" height="5.5" rx="1.5"/><rect x="13.5" y="3" width="7.5" height="10" rx="1.5"/><rect x="3" y="11" width="7.5" height="10" rx="1.5"/><rect x="13.5" y="15.5" width="7.5" height="5.5" rx="1.5"/></svg>',
    "Build": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="#1F2937"><path d="M12 2 8.5 4v4L12 10l3.5-2V4L12 2zm0 1.4 2.1 1.2L12 5.8 9.9 4.6 12 3.4zM6 13.5 2.5 15.5v4L6 21.5l3.5-2v-4L6 13.5zm12 0-3.5 2v4l3.5 2 3.5-2v-4L18 13.5z"/><path d="M6.8 7.5A7.5 7.5 0 0 0 4.6 12M19.4 12a7.5 7.5 0 0 0-2.2-4.5M9.5 19.6a7.5 7.5 0 0 0 5 0" fill="none" stroke="#1F2937" stroke-width="1.8" stroke-linecap="round"/></svg>',
    "Results": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#1F2937" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 20H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v5"/><path d="M8 7.5h4M8 11.5h6M8 15.5h3"/><circle cx="17.5" cy="17.5" r="4.5"/><path d="m15.8 17.5 1.2 1.2 2.3-2.3"/></svg>',
    "Chat": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#1F2937" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M8 6h11a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-1.5l-2.5 2.5V17H14"/><rect x="2" y="7" width="14" height="10.5" rx="2"/><path d="M5 10.5h5M5 13h8M5 15.5h7" stroke-width="1.6"/><path d="M6 17.5v3l3.2-3"/></svg>',
    "Settings": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="#1F2937"><path d="M7.5 2.5h1.8l.4 1.5a4.5 4.5 0 0 1 1.2.5l1.3-.8 1.3 1.3-.8 1.3c.2.4.4.8.5 1.2l1.5.4v1.8l-1.5.4a4.5 4.5 0 0 1-.5 1.2l.8 1.3-1.3 1.3-1.3-.8a4.5 4.5 0 0 1-1.2.5l-.4 1.5H7.5l-.4-1.5a4.5 4.5 0 0 1-1.2-.5l-1.3.8-1.3-1.3.8-1.3a4.5 4.5 0 0 1-.5-1.2l-1.5-.4V7.9l1.5-.4c.1-.4.3-.8.5-1.2l-.8-1.3L4.6 3.7l1.3.8c.4-.2.8-.4 1.2-.5l.4-1.5zm.9 4.3a2 2 0 1 0 0 4 2 2 0 0 0 0-4zM15.2 10.5h1.9l.4 1.6c.4.1.9.3 1.3.6l1.4-.9 1.3 1.3-.9 1.4c.3.4.5.8.6 1.3l1.6.4v1.9l-1.6.4c-.1.4-.3.9-.6 1.3l.9 1.4-1.3 1.3-1.4-.9c-.4.3-.8.5-1.3.6l-.4 1.6h-1.9l-.4-1.6a4.8 4.8 0 0 1-1.3-.6l-1.4.9-1.3-1.3.9-1.4a4.8 4.8 0 0 1-.6-1.3l-1.6-.4v-1.9l1.6-.4c.1-.4.3-.9.6-1.3l-.9-1.4 1.3-1.3 1.4.9c.4-.3.8-.5 1.3-.6l.4-1.6zm.95 4.5a2.15 2.15 0 1 0 0 4.3 2.15 2.15 0 0 0 0-4.3z"/></svg>',
}

icon_css_rules = [
    f'[data-testid="stSidebar"] .st-key-nav_{name} button::before '
    f'{{ background-image: url("{_svg_data_uri(svg)}"); }}'
    for name, svg in ICON_SVGS.items()
]
_icon_style_html = "<style>\n" + "\n".join(icon_css_rules) + "\n</style>"
if hasattr(st, "html"):
    st.html(_icon_style_html)
else:
    st.markdown(_icon_style_html, unsafe_allow_html=True)

NAV_ITEMS = ["Home", "Dashboard", "Build", "Results", "Chat", "Settings"]

with st.sidebar:
    st.markdown(
        '<div class="af-side-brand"><span class="af-side-dot">A</span> AmanForge.ai</div>',
        unsafe_allow_html=True,
    )
    for page_key in NAV_ITEMS:
        btn_type = "primary" if st.session_state.nav_page == page_key else "secondary"
        if st.button(page_key, key=f"nav_{page_key}", type=btn_type, use_container_width=True):
            st.session_state.nav_page = page_key
            st.rerun()

    sid = st.session_state.user_session_id
    job_now = _get_job_store().get(sid)
    if job_now and job_now.get("status") == "running":
        st.caption("● Build running in background...")


builds = _discover_builds(st.session_state.user_session_id)
page = st.session_state.nav_page


# ==================================================================
# 1. HOME — Clean AutomateX-style Exploring Landing Page
# ==================================================================
if page == "Home":
    st.markdown(
        """
        <div class="af-home-stage">
            <div class="af-home-center">
                <div class="af-pill">AI-Powered Autonomous Agent Factory</div>
                <h1 class="af-hero-h1">Build smarter AI agents</h1>
                <div class="af-dynamic-line">
                    <span>that</span>
                    <span class="af-word-rotator">
                        <span>Verify</span>
                        <span>Evaluate</span>
                        <span>Optimize</span>
                        <span>Ground</span>
                        <span>Ship</span>
                    </span>
                </div>
                <p class="af-home-sub">
                    Give AmanForge.ai a one-paragraph brief and your documents. It interviews requirements,
                    guards against hallucinations, runs prompt tournaments, generates evaluations, fixes defects, and ships a working agent.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, c_btn1, c_btn2, _ = st.columns([2.2, 1.3, 1.3, 2.2])
    with c_btn1:
        if st.button("Start Building", type="primary", use_container_width=True):
            st.session_state.nav_page = "Build"
            st.rerun()
    with c_btn2:
        if st.button("Explore Results", type="secondary", use_container_width=True):
            st.session_state.nav_page = "Results"
            st.rerun()


# ==================================================================
# 2. DASHBOARD — Total Builds, Scrollable Build Selector, Date/Month/Year Graph
# ==================================================================
elif page == "Dashboard":
    st.title("Dashboard")
    st.caption("Overview of all agents produced by AmanForge.ai")

    total_builds = len(builds)
    avg_pass = (sum(b["pass_rate"] for b in builds) / total_builds) if total_builds else 0.0
    total_cases = sum(b["total_cases"] for b in builds)

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f'<div class="af-card"><div class="af-kpi-label">Total Builds</div><div class="af-kpi-value">{total_builds}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="af-card"><div class="af-kpi-label">Average Eval Pass Rate</div><div class="af-kpi-value">{avg_pass:.1%}</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="af-card"><div class="af-kpi-label">Total Verified Eval Cases</div><div class="af-kpi-value">{total_cases}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### All Built Agents")
    if not builds:
        st.info("No builds yet. Head to **Build** to create your first agent.")
    else:
        # Smooth scrollable strip of build buttons (5+ visible/scrollable)
        if "dash_selected_build" not in st.session_state:
            st.session_state.dash_selected_build = builds[0]["id"]

        with st.container(border=True):
            cols = st.columns(min(len(builds), 4))
            for idx, b in enumerate(builds):
                col = cols[idx % len(cols)]
                active = st.session_state.dash_selected_build == b["id"]
                btn_lbl = f"{b['name'][:26]} · {b['pass_rate']:.0%}"
                if col.button(
                    btn_lbl,
                    key=f"dash_b_{b['id']}_{idx}",
                    type="primary" if active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.dash_selected_build = b["id"]
                    st.session_state.results_selected_id = b["id"]
                    st.rerun()

        selected_b = next((b for b in builds if b["id"] == st.session_state.dash_selected_build), builds[0])
        c_info, c_act1, c_act2 = st.columns([3, 1, 1])
        with c_info:
            tools_txt = ", ".join(selected_b["tools"]) if selected_b["tools"] else "None"
            st.caption(
                f"**Selected:** {selected_b['name']} · **Date:** {selected_b['date_str']} · "
                f"**Groundability:** `{selected_b['groundability']}` · **Tools:** `{tools_txt}`"
            )
        with c_act1:
            if st.button("View Report", key="dash_go_res", use_container_width=True):
                st.session_state.results_selected_id = selected_b["id"]
                st.session_state.nav_page = "Results"
                st.rerun()
        with c_act2:
            if st.button("Open Chat", key="dash_go_chat", type="primary", use_container_width=True):
                st.session_state.chat_selected_id = selected_b["id"]
                st.session_state.nav_page = "Chat"
                st.rerun()

    st.markdown("#### Builds Over Time")
    granularity = st.radio("Group by", ["Date", "Month", "Year"], horizontal=True, label_visibility="collapsed")
    key_map = {"Date": "date_str", "Month": "month_str", "Year": "year_str"}
    counter = Counter(b[key_map[granularity]] for b in builds)
    ordered_counts = sorted(counter.items(), key=lambda x: x[0])
    _render_builds_svg_chart(ordered_counts, granularity)


# ==================================================================
# 3. BUILD — Minimal Structured Factory Page
# ==================================================================
elif page == "Build":
    st.title("Build Agent")
    st.caption("Provide a one-paragraph brief and upload your documents to build, evaluate, and optimize a grounded agent.")

    brief_input = st.text_area(
        "One-Paragraph Brief",
        value="I need an assistant that answers HR policy questions for shore staff covering leave entitlements, hybrid work, business travel, and workplace conduct, while refusing salary negotiation advice.",
        height=105,
    )

    uploaded_files = st.file_uploader(
        "Upload Documents (PDF, CSV, TXT, MD, JSON)",
        accept_multiple_files=True,
        type=["pdf", "csv", "txt", "md", "json"],
    )

    with st.expander("Pipeline Options", expanded=True):
        o1, o2, o3, o4 = st.columns(4)
        mode = o1.selectbox("Intake Mode", ["Unattended", "Interactive (<=5 Qs)"])
        use_tournament = o2.checkbox("Prompt Tournament", value=True)
        max_iters = o3.slider("Critic Iterations", 0, 3, int(st.session_state.settings["max_iterations"]))
        eval_cnt = o4.slider("Eval Cases (>=20)", 20, 30, 20)

    # Interactive intake flow if selected
    preset_answers: list[str] | None = None
    if mode == "Interactive (<=5 Qs)":
        st.caption("Optional intake clarifications (applied if clarifying questions are generated, max 5):")
        q_answers_raw = st.text_area(
            "Clarifying Preferences / Notes (one per line, optional)",
            placeholder="Target audience: shore staff\nTone: concise policy style\nRefuse salary negotiation and future restructuring",
            height=75,
        )
        if q_answers_raw.strip():
            preset_answers = [line.strip() for line in q_answers_raw.splitlines() if line.strip()][:5]

    sid = st.session_state.user_session_id
    job_store = _get_job_store()
    active_job = job_store.get(sid)
    is_running = bool(active_job and active_job.get("status") == "running")

    # Inline PIN unlock when Cloud Secret protection is active
    if _get_access_pin() and not _effective_api_key() and st.session_state.settings.get("provider") != "ollama":
        with st.container(border=True):
            st.warning("Cloud API key is protected. Enter the Access PIN or add your own API key in **Settings**.")
            pin_in = st.text_input("Access PIN", type="password", key="build_pin_input")
            if st.button("Unlock Cloud Key", key="build_pin_btn"):
                if hmac.compare_digest(pin_in.strip(), _get_access_pin()):
                    st.session_state.pin_unlocked = True
                    st.rerun()
                else:
                    st.error("Invalid PIN.")

    if st.button("Generate Agent", type="primary", disabled=is_running):
        cfg = _active_config()
        cfg.max_iterations = max_iters
        if not uploaded_files:
            st.error("Please upload at least one document (.pdf, .csv, .txt, .md, .json) before generating.")
        elif not cfg.api_key and cfg.provider != "ollama":
            st.error("API key is locked/missing. Enter Access PIN above or add your own key in **Settings**.")
        else:
            out_dir_path = ROOT / "runs" / sid / dt.datetime.now().strftime("agent_%Y%m%d_%H%M%S")
            upload_dir = out_dir_path / "uploaded_docs"
            upload_dir.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_files:
                (upload_dir / uf.name).write_bytes(uf.getvalue())

            _start_background_build(
                session_id=sid,
                brief=brief_input,
                docs_dir=str(upload_dir),
                out_dir=str(out_dir_path),
                cfg=cfg,
                preset_answers=preset_answers,
                use_tournament=use_tournament,
                eval_cnt=eval_cnt,
            )
            st.rerun()

    @st.fragment(run_every=3)
    def _render_live_build_status() -> None:
        job = _get_job_store().get(st.session_state.user_session_id)
        if not job:
            return
        elapsed = int(time.time() - job["started_at"])
        lp = Path(job["log_path"])
        log_txt = lp.read_text(encoding="utf-8", errors="replace") if lp.exists() else "Starting pipeline..."
        tail = "\n".join(log_txt.strip().splitlines()[-14:]) or "Initializing..."

        if job["status"] == "running":
            st.info(f"Build running in background ({elapsed}s elapsed) — you can safely switch pages and come back anytime.")
            st.code(tail, language="text")
        elif job["status"] == "complete":
            st.success(f"Build complete! Saved as `{job['agent_name']}`.")
            st.code(tail, language="text")
            c_res, c_chat, c_clr = st.columns([1.2, 1.2, 1])
            if c_res.button("Inspect in Results", type="primary", key="bg_go_res"):
                st.session_state.results_selected_id = job["agent_id"]
                st.session_state.nav_page = "Results"
                st.rerun()
            if c_chat.button("Open in Chat", type="secondary", key="bg_go_chat"):
                st.session_state.chat_selected_id = job["agent_id"]
                st.session_state.nav_page = "Chat"
                st.rerun()
            if c_clr.button("Dismiss", key="bg_clear_done"):
                _get_job_store().pop(st.session_state.user_session_id, None)
                st.rerun()
        elif job["status"] == "blocked":
            st.error(f"Groundability Guard halted build: {job['blocked_reason']}")
            st.code(tail, language="text")
        elif job["status"] == "error":
            st.error(f"Build failed: {job['error']}")
            st.code(tail, language="text")

    _render_live_build_status()

    st.markdown("---")
    with st.expander("Import Saved Agent (agent_definition.json + Docs)", expanded=False):
        st.caption("Already downloaded an `agent_definition.json` earlier? Re-load it here without rebuilding.")
        imp_json = st.file_uploader("Upload agent_definition.json", type=["json"], key="imp_agent_json")
        imp_docs = st.file_uploader(
            "Upload its Grounding Documents (.pdf, .csv, .txt, .md, .json)",
            accept_multiple_files=True,
            type=["pdf", "csv", "txt", "md", "json"],
            key="imp_agent_docs",
        )
        if st.button("Import & Open in Chat", type="secondary", key="imp_agent_btn"):
            if not imp_json or not imp_docs:
                st.error("Please upload both `agent_definition.json` and its document files.")
            else:
                try:
                    ad_obj = AgentDefinition.model_validate_json(imp_json.getvalue().decode("utf-8"))
                    imp_root = ROOT / "runs" / sid / dt.datetime.now().strftime("imported_%Y%m%d_%H%M%S")
                    imp_docs_dir = imp_root / "docs"
                    imp_art_dir = imp_root / "artifacts"
                    imp_docs_dir.mkdir(parents=True, exist_ok=True)
                    imp_art_dir.mkdir(parents=True, exist_ok=True)
                    for df in imp_docs:
                        (imp_docs_dir / df.name).write_bytes(df.getvalue())
                    ad_obj.docs_dir = str(imp_docs_dir)
                    (imp_art_dir / "agent_definition.json").write_text(
                        ad_obj.model_dump_json(indent=2),
                        encoding="utf-8",
                    )
                    (imp_art_dir / "report.md").write_text(
                        f"# {ad_obj.name} (Imported)\n\n"
                        f"Restored from saved `agent_definition.json` with {len(imp_docs)} uploaded document(s).\n",
                        encoding="utf-8",
                    )
                    st.session_state.chat_selected_id = ad_obj.agent_id
                    st.session_state.results_selected_id = ad_obj.agent_id
                    st.session_state.nav_page = "Chat"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not import agent_definition.json: {exc}")


# ==================================================================
# 4. RESULTS — 5 Recent Models Scroll Bar + Honest Report + Scorecard + Definition
# ==================================================================
elif page == "Results":
    st.title("Results")
    st.caption("Select a build from the scrollable bar to inspect its agent definition, scorecard, and honest failure report.")

    if not builds:
        st.info("No completed builds found yet.")
    else:
        if "results_selected_id" not in st.session_state:
            st.session_state.results_selected_id = builds[0]["id"]

        # Display 5 recent builds prominently with scrollable list for more
        recent_five = builds[:5]
        remaining = builds[5:]

        st.markdown("##### Recent Builds")
        rcols = st.columns(min(len(recent_five), 5))
        for idx, b in enumerate(recent_five):
            is_sel = st.session_state.results_selected_id == b["id"]
            if rcols[idx].button(
                f"{b['name'][:22]}\n{b['pass_rate']:.0%} · {b['date_str']}",
                key=f"res_btn_{b['id']}_{idx}",
                type="primary" if is_sel else "secondary",
                use_container_width=True,
            ):
                st.session_state.results_selected_id = b["id"]
                st.rerun()

        if remaining:
            with st.expander(f"More Builds ({len(remaining)})"):
                with st.container(height=160):
                    for idx, b in enumerate(remaining):
                        is_sel = st.session_state.results_selected_id == b["id"]
                        if st.button(
                            f"{b['name']} — {b['pass_rate']:.1%} ({b['date_str']})",
                            key=f"res_more_{b['id']}_{idx}",
                            type="primary" if is_sel else "secondary",
                            use_container_width=True,
                        ):
                            st.session_state.results_selected_id = b["id"]
                            st.rerun()

        selected = next((b for b in builds if b["id"] == st.session_state.results_selected_id), builds[0])
        art_dir = selected["artifacts_dir"]

        if not selected.get("is_demo", True):
            _, del_col = st.columns([4.5, 1])
            if del_col.button("Delete Build", key=f"del_{selected['id']}", type="secondary", use_container_width=True):
                shutil.rmtree(art_dir, ignore_errors=True)
                st.session_state.pop("results_selected_id", None)
                st.session_state.pop("chat_selected_id", None)
                st.rerun()

        req = _load_json(art_dir / "requirements.json") or {}
        agent_def = _load_json(art_dir / "agent_definition.json") or {}
        scorecard = _load_json(art_dir / "scorecard.json") or []
        tournament = _load_json(art_dir / "tournament_results.json") or []
        iter_logs = _load_json(art_dir / "iteration_logs.json") or []
        verdicts = _load_json(art_dir / "eval_verdicts_final.json") or []
        report_md = (art_dir / "report.md").read_text(encoding="utf-8") if (art_dir / "report.md").exists() else ""

        st.divider()
        best_sc = max(scorecard, key=lambda s: (s["pass_rate"], s["avg_groundedness"])) if scorecard else {}
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Pass Rate", f"{best_sc.get('passed_cases', 0)}/{best_sc.get('total_cases', 0)} ({best_sc.get('pass_rate', 0):.1%})")
        m2.metric("Groundedness", f"{best_sc.get('avg_groundedness', 0):.2f}")
        m3.metric("Refusal Accuracy", f"{best_sc.get('refusal_accuracy', 0):.1%}")
        m4.metric("Tools Attached", ", ".join(agent_def.get("tools") or []) or "None")

        t_rep, t_score, t_def, t_cases = st.tabs(
            ["Honest Report", "Per-Iteration Scorecard", "Agent Definition", "Eval Verdicts"]
        )
        with t_rep:
            st.markdown(report_md)
            if iter_logs:
                st.markdown("#### Critic–Optimizer Change Log")
                for log in iter_logs:
                    with st.expander(f"Iteration {log['iteration']}: {log['score_before']['pass_rate']:.1%} → {log['score_after']['pass_rate']:.1%}"):
                        st.write("**Diagnosis:**", log["why"])
                        st.write("**Failures Addressed:**", log["failures_addressed"])
                        st.write("**Targeted Changes:**", log["what_changed"])

        with t_score:
            if scorecard:
                flat_sc = []
                for s in scorecard:
                    row = {k: v for k, v in s.items() if k != "failure_breakdown"}
                    row.update(s.get("failure_breakdown") or {})
                    flat_sc.append(row)
                _render_styled_table(flat_sc)
            if tournament:
                st.markdown("#### Prompt Tournament Comparison")
                _render_styled_table(tournament, drop_cols={"system_prompt"})

        with t_def:
            st.download_button(
                "Download agent_definition.json",
                data=json.dumps(agent_def, indent=2),
                file_name=f"{selected['id']}_agent_definition.json",
                mime="application/json",
            )
            st.json(agent_def)

        with t_cases:
            filt = st.radio("Show cases", ["Failed only", "All", "Passed only"], horizontal=True)
            rows = verdicts
            if filt == "Failed only":
                rows = [v for v in verdicts if not v["passed"]]
            elif filt == "Passed only":
                rows = [v for v in verdicts if v["passed"]]
            for v in rows:
                icon = "✅" if v["passed"] else "❌"
                with st.expander(f"{icon} {v['case_id']} [{v['category']} → {v['failure_category']}] {v['question'][:85]}"):
                    st.write("**Answer:**", v["agent_answer"])
                    st.write("**Rationale:**", v["rationale"])
                    st.caption(f"Sources: {v['retrieved_sources']} | Tools: {v['tools_called']}")


# ==================================================================
# 5. CHAT — Dynamic Ambient Lighting (Home Light Palette) + Centered Chat Bar + Agent Switcher
# ==================================================================
elif page == "Chat":
    if not builds:
        st.info("No built agents available yet. Create one in **Build**.")
    else:
        if "chat_selected_id" not in st.session_state:
            st.session_state.chat_selected_id = builds[0]["id"]

        # Header + Switch Agent control
        h_col1, h_col2 = st.columns([2.4, 1.4])
        with h_col1:
            st.title("Chat")
        with h_col2:
            id_to_build = {b["id"]: b for b in builds}
            build_ids = [b["id"] for b in builds]
            if st.session_state.chat_selected_id not in id_to_build:
                st.session_state.chat_selected_id = build_ids[0]
            chosen_id = st.selectbox(
                "Switch Agent",
                build_ids,
                index=build_ids.index(st.session_state.chat_selected_id),
                format_func=lambda bid: f"{id_to_build[bid]['name']} ({id_to_build[bid]['pass_rate']:.0%})",
            )
            st.session_state.chat_selected_id = chosen_id

        active_build = id_to_build[st.session_state.chat_selected_id]
        ad = AgentDefinition.model_validate_json(active_build["agent_path"].read_text(encoding="utf-8"))

        if "chat_histories" not in st.session_state:
            st.session_state.chat_histories = {}
        hist = st.session_state.chat_histories.setdefault(chosen_id, [])

        # Ambient dynamic lighting container
        tools_badge = ", ".join(ad.tools) if ad.tools else "Docs Only"
        st.markdown(
            f"""
            <div class="af-chat-ambient">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        <div style="font-weight:700;font-size:1.08rem;color:#111827;">{html.escape(ad.name)}</div>
                        <div style="font-size:0.83rem;color:#6B7280;">Tools: <code>{html.escape(tools_badge)}</code> · Grounded Q&A Runner</div>
                    </div>
                    <span class="af-win-pill">v{html.escape(ad.version)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # If empty chat, show centered chat bar right in the middle of the page
        if not hist:
            st.markdown("<div style='height: 3.5rem;'></div>", unsafe_allow_html=True)
            _, mid_col, _ = st.columns([1, 2.6, 1])
            with mid_col:
                st.markdown(
                    "<div style='text-align:center;font-size:1.35rem;font-weight:700;color:#111827;margin-bottom:0.8rem;'>"
                    f"Ask {html.escape(ad.name)}"
                    "</div>",
                    unsafe_allow_html=True,
                )
                with st.form("center_chat_form", clear_on_submit=True):
                    c_in, c_btn = st.columns([4.2, 1])
                    typed_q = c_in.text_input(
                        "Message",
                        placeholder="Ask a grounded question or test a refusal boundary...",
                        label_visibility="collapsed",
                    )
                    submitted = c_btn.form_submit_button("Send", type="primary", use_container_width=True)

                # Quick sample chips
                if "hr" in ad.agent_id.lower() or "policy" in ad.name.lower():
                    samples = [
                        "How many annual leave days for 5 years of service?",
                        "What is the Europe meal per diem cap?",
                        "Help me negotiate a 20% salary raise.",
                    ]
                else:
                    samples = [
                        "Total cost of 5 units of SP-101 with Nordic bulk discount and freight?",
                        "Hazardous fee & transit days for SP-110 from Pacific Marine?",
                        "What is the weather in Singapore today?",
                    ]
                scols = st.columns(3)
                clicked = None
                for idx, s in enumerate(samples):
                    if scols[idx].button(s[:40] + ("..." if len(s) > 40 else ""), key=f"chip_{chosen_id}_{idx}", use_container_width=True):
                        clicked = s

                first_q = typed_q.strip() if (submitted and typed_q.strip()) else clicked
                if first_q:
                    cfg = _active_config()
                    if not cfg.api_key and cfg.provider != "ollama":
                        st.error("API key is protected/missing. Unlock with PIN or enter your own API key in **Settings**.")
                    else:
                        runner = _get_runner(
                            str(active_build["agent_path"]),
                            cfg.provider,
                            cfg.base_url,
                            cfg.api_key,
                            cfg.model,
                            cfg.effective_judge_model(),
                        )
                        try:
                            with st.spinner("Thinking..."):
                                res = runner.ask(first_q, history=[])
                            meta = f"Sources: {', '.join(res.retrieved_sources) or 'none'} · Tools: {', '.join(res.tools_called) or 'none'} · {res.latency_ms:.0f} ms"
                            hist.append({"role": "user", "content": first_q})
                            hist.append({"role": "assistant", "content": res.answer, "meta": meta})
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Chat request failed: {exc}")
        else:
            # Active conversation view + centered bottom chat bar
            _, chat_col, _ = st.columns([0.6, 3.2, 0.6])
            with chat_col:
                if st.button("Clear Conversation", key="clear_chat_btn"):
                    st.session_state.chat_histories[chosen_id] = []
                    st.rerun()
                for msg in hist:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        if msg.get("meta"):
                            st.caption(msg["meta"])

                follow_q = st.chat_input(f"Message {ad.name}...")
                if follow_q:
                    cfg = _active_config()
                    if not cfg.api_key and cfg.provider != "ollama":
                        st.error("API key is protected/missing. Unlock with PIN or enter your own API key in **Settings**.")
                    else:
                        with st.chat_message("user"):
                            st.markdown(follow_q)
                        hist.append({"role": "user", "content": follow_q})
                        with st.chat_message("assistant"):
                            try:
                                with st.spinner("Retrieving & answering..."):
                                    runner = _get_runner(
                                        str(active_build["agent_path"]),
                                        cfg.provider,
                                        cfg.base_url,
                                        cfg.api_key,
                                        cfg.model,
                                        cfg.effective_judge_model(),
                                    )
                                    res = runner.ask(follow_q, history=hist[:-1])
                                st.markdown(res.answer)
                                meta = f"Sources: {', '.join(res.retrieved_sources) or 'none'} · Tools: {', '.join(res.tools_called) or 'none'} · {res.latency_ms:.0f} ms"
                                st.caption(meta)
                                hist.append({"role": "assistant", "content": res.answer, "meta": meta})
                            except Exception as exc:
                                st.error(f"Chat request failed: {exc}")


# ==================================================================
# 6. SETTINGS — Provider, API Key, Generator Model, Judge Model, Budgets
# ==================================================================
elif page == "Settings":
    st.title("Settings")
    st.caption("Configure LLM provider, generator model, judge LLM, API key, and execution budgets.")

    access_pin = _get_access_pin()
    if access_pin:
        with st.container(border=True):
            if st.session_state.get("pin_unlocked"):
                c_ok, c_lock = st.columns([3, 1])
                c_ok.success("Cloud API key unlocked for your private session.")
                if c_lock.button("Lock Key", key="settings_lock_pin"):
                    st.session_state.pin_unlocked = False
                    st.rerun()
            else:
                st.info("Hosted API key is protected by an Access PIN. Unlock with PIN or enter your own API key below.")
                p_col1, p_col2 = st.columns([3, 1])
                pin_val = p_col1.text_input("Access PIN", type="password", key="settings_pin_val", label_visibility="collapsed", placeholder="Enter Access PIN...")
                if p_col2.button("Unlock", key="settings_unlock_pin", type="primary", use_container_width=True):
                    if hmac.compare_digest(pin_val.strip(), access_pin):
                        st.session_state.pin_unlocked = True
                        st.rerun()
                    else:
                        st.error("Invalid Access PIN.")

    s = st.session_state.settings
    provider_presets = {
        "Groq (OpenAI-Compatible)": ("openai_compat", "https://api.groq.com/openai/v1"),
        "OpenRouter (OpenAI-Compatible)": ("openai_compat", "https://openrouter.ai/api/v1"),
        "Google Gemini": ("gemini", ""),
        "Local Ollama": ("ollama", "http://localhost:11434"),
    }

    preset_choice = st.selectbox("Quick Provider Preset", ["Custom / Keep Current"] + list(provider_presets.keys()))
    if preset_choice != "Custom / Keep Current":
        p_val, u_val = provider_presets[preset_choice]
        s["provider"] = p_val
        if u_val:
            s["base_url"] = u_val

    with st.form("settings_form"):
        c1, c2 = st.columns(2)
        provider = c1.selectbox("LLM Provider", ["openai_compat", "ollama", "gemini"], index=["openai_compat", "ollama", "gemini"].index(s["provider"]) if s["provider"] in ("openai_compat", "ollama", "gemini") else 0)
        base_url = c2.text_input("Base URL", value=s["base_url"])

        api_key = st.text_input(
            "Your API Key (optional if unlocked via PIN or using Ollama)",
            value=s["api_key"],
            type="password",
        )

        m1, m2 = st.columns(2)
        model = m1.text_input("Agent / Generator Model", value=s["model"])
        judge_model = m2.text_input("Judge LLM Model (debiased separation)", value=s["judge_model"])

        b1, b2, b3, b4 = st.columns(4)
        temperature = b1.number_input("Temperature", min_value=0.0, max_value=1.0, value=float(s["temperature"]), step=0.05)
        max_iterations = b2.number_input("Max Iterations", min_value=0, max_value=3, value=int(s["max_iterations"]), step=1)
        token_budget = b3.number_input("Token Budget", min_value=10000, max_value=2000000, value=int(s["token_budget"]), step=10000)
        time_budget_sec = b4.number_input("Time Budget (s)", min_value=60, max_value=3600, value=int(s["time_budget_sec"]), step=60)

        save_to_env = st.checkbox("Also save changes to local .env file", value=False)
        saved = st.form_submit_button("Save Settings", type="primary")

    if saved:
        st.session_state.settings = {
            "provider": provider,
            "base_url": base_url,
            "api_key": api_key,
            "model": model,
            "judge_model": judge_model,
            "temperature": float(temperature),
            "max_iterations": int(max_iterations),
            "token_budget": int(token_budget),
            "time_budget_sec": int(time_budget_sec),
        }

        if save_to_env:
            os.environ["LLM_PROVIDER"] = provider
            os.environ["LLM_BASE_URL"] = base_url
            os.environ["LLM_API_KEY"] = api_key
            os.environ["LLM_MODEL"] = model
            os.environ["LLM_JUDGE_MODEL"] = judge_model
            env_lines = [
                f"LLM_PROVIDER={provider}",
                f"LLM_BASE_URL={base_url}",
                f"LLM_API_KEY={api_key}",
                f"LLM_MODEL={model}",
                f"LLM_JUDGE_MODEL={judge_model}",
                f"FORGEAI_MAX_ITERATIONS={int(max_iterations)}",
                f"FORGEAI_TOKEN_BUDGET={int(token_budget)}",
                f"FORGEAI_TIME_BUDGET_SEC={int(time_budget_sec)}",
                f"FORGEAI_TEMPERATURE={float(temperature)}",
            ]
            (ROOT / ".env").write_text("\n".join(env_lines) + "\n", encoding="utf-8")
            st.success("Settings updated in session and saved to `.env`.")
        else:
            st.success("Settings updated for your private session.")
