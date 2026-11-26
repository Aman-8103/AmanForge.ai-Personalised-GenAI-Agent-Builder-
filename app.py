"""AmanForge.ai — Enterprise Autonomous Agent Factory & QA Studio (Burgundy & Gold Edition)."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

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


def _sync_streamlit_secrets_to_env() -> None:
    """Allow Streamlit Community Cloud st.secrets to populate ForgeConfig env vars."""
    local_secrets = Path(__file__).resolve().parent / ".streamlit" / "secrets.toml"
    home_secrets = Path.home() / ".streamlit" / "secrets.toml"
    if os.environ.get("LLM_API_KEY") and not local_secrets.exists() and not home_secrets.exists():
        return
    try:
        for key in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "LLM_JUDGE_MODEL"):
            if key in st.secrets and not os.environ.get(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


_sync_streamlit_secrets_to_env()

# ------------------------------------------------------------------
# Custom Luxury Burgundy & Burnished Gold Enterprise AI Styling
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

    /* Main canvas */
    .stApp {
        background: radial-gradient(circle at 18% 12%, #2A0E19 0%, #16090F 48%, #0E060A 100%);
        color: #FAF6F0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E0B13 0%, #13070C 100%);
        border-right: 1px solid rgba(212, 175, 55, 0.25);
    }
    [data-testid="stSidebar"] * {
        color: #F4ECE6;
    }

    /* Hero banner */
    .af-hero {
        background: linear-gradient(135deg, rgba(102, 20, 42, 0.72) 0%, rgba(34, 12, 21, 0.92) 60%, rgba(20, 9, 14, 0.96) 100%);
        border: 1px solid rgba(212, 175, 55, 0.38);
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(243, 229, 171, 0.16);
    }
    .af-brand-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .af-brand {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 2.15rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #F7E7B4 0%, #D4AF37 55%, #F2D06B 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.15;
    }
    .af-tagline {
        color: #DFC9CF;
        font-size: 0.96rem;
        margin-top: 0.35rem;
    }
    .af-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #F7E7B4;
        background: rgba(122, 28, 51, 0.65);
        border: 1px solid rgba(212, 175, 55, 0.55);
    }
    .af-pipeline-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 1rem;
    }
    .af-step-pill {
        font-size: 0.76rem;
        font-weight: 500;
        color: #F3E5AB;
        background: rgba(20, 8, 13, 0.68);
        border: 1px solid rgba(212, 175, 55, 0.25);
        border-radius: 8px;
        padding: 0.28rem 0.65rem;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: linear-gradient(160deg, rgba(44, 15, 27, 0.85) 0%, rgba(22, 9, 15, 0.95) 100%);
        border: 1px solid rgba(212, 175, 55, 0.28);
        border-top: 2px solid #D4AF37;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
    }
    [data-testid="stMetricLabel"] {
        color: #D7C1C8 !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    [data-testid="stMetricValue"] {
        color: #F5DF98 !important;
        font-weight: 700 !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: rgba(26, 10, 17, 0.75);
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid rgba(212, 175, 55, 0.2);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #D8C4CA;
        font-weight: 500;
        padding: 0.5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6E1830 0%, #4C1021 100%) !important;
        color: #F7E7B4 !important;
        border: 1px solid rgba(212, 175, 55, 0.5) !important;
    }

    /* Buttons */
    .stButton > button[kind="primary"], .stButton > button[data-testid="baseButton-primary"] {
        background: linear-gradient(135deg, #E5C158 0%, #C59B27 100%) !important;
        color: #1A080E !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 16px rgba(212, 175, 55, 0.28);
    }
    .stButton > button[kind="secondary"], .stButton > button[data-testid="baseButton-secondary"] {
        background: rgba(58, 17, 32, 0.78) !important;
        color: #F5E6B8 !important;
        border: 1px solid rgba(212, 175, 55, 0.35) !important;
        border-radius: 10px !important;
    }
    .stButton > button:hover {
        border-color: #F3E5AB !important;
        transform: translateY(-1px);
    }

    /* Expanders & Cards */
    [data-testid="stExpander"] {
        background: rgba(29, 12, 20, 0.75);
        border: 1px solid rgba(212, 175, 55, 0.22);
        border-radius: 10px;
    }

    /* Inputs */
    .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {
        background-color: #1C0B13 !important;
        border-color: rgba(212, 175, 55, 0.28) !important;
        color: #FAF6F0 !important;
        border-radius: 9px !important;
    }

    /* Custom Enterprise Tables */
    .af-table-wrap {
        overflow-x: auto;
        border-radius: 12px;
        border: 1px solid rgba(212, 175, 55, 0.3);
        margin: 0.6rem 0 1.2rem 0;
        background: rgba(24, 10, 16, 0.88);
    }
    table.af-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
    }
    table.af-table thead tr {
        background: linear-gradient(90deg, #5E1428 0%, #3E0D1B 100%);
        color: #F7E7B4;
        text-align: left;
    }
    table.af-table th {
        padding: 0.7rem 0.9rem;
        font-weight: 600;
        border-bottom: 1px solid rgba(212, 175, 55, 0.4);
        white-space: nowrap;
    }
    table.af-table td {
        padding: 0.62rem 0.9rem;
        border-bottom: 1px solid rgba(212, 175, 55, 0.12);
        color: #F3ECE8;
    }
    table.af-table tbody tr:hover {
        background: rgba(122, 28, 51, 0.22);
    }
    .af-win-pill {
        background: rgba(212, 175, 55, 0.2);
        color: #F7E7B4;
        border: 1px solid rgba(212, 175, 55, 0.55);
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
    }
    .af-sidebar-card {
        background: rgba(45, 16, 28, 0.65);
        border: 1px solid rgba(212, 175, 55, 0.25);
        border-radius: 12px;
        padding: 0.85rem;
        margin-bottom: 0.85rem;
    }
    .af-sidebar-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.55rem;
        font-weight: 700;
        background: linear-gradient(90deg, #F7E7B4, #D4AF37);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.15rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT = Path(__file__).resolve().parent
DEMOS = {
    "Demo 1: HR Policy Assistant": ROOT / "demos" / "hr_policy_assistant" / "artifacts",
    "Demo 2: Ship-Spares Procurement Assistant": ROOT / "demos" / "ship_spares_procurement" / "artifacts",
}


def _load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _render_styled_table(rows: list[dict], drop_cols: set[str] | None = None) -> None:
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
                cell = '<span class="af-win-pill">WINNER</span>'
            elif c == "selected" and v is False:
                cell = "—"
            elif isinstance(v, float):
                cell = f"{v:.1%}" if any(k in c for k in ("rate", "accuracy")) else f"{v:.2f}"
            else:
                cell = html.escape(str(v))
            tds.append(f"<td>{cell}</td>")
        trs.append("<tr>" + "".join(tds) + "</tr>")
    table_html = (
        f'<div class="af-table-wrap"><table class="af-table">'
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody>"
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _find_all_agents() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for label, art_dir in DEMOS.items():
        p = art_dir / "agent_definition.json"
        if p.exists():
            found[label] = p
    runs_dir = ROOT / "runs"
    if runs_dir.exists():
        for p in sorted(runs_dir.rglob("agent_definition.json")):
            found[f"Custom: {p.parent.name}"] = p
    return found


@st.cache_resource
def _get_runner(agent_path_str: str) -> AgentRunner:
    _sync_streamlit_secrets_to_env()
    cfg = ForgeConfig(
        provider=os.getenv("LLM_PROVIDER", "openai_compat"),
        base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        api_key=os.getenv("LLM_API_KEY", ""),
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
        judge_model=os.getenv("LLM_JUDGE_MODEL", ""),
    )
    return AgentRunner.from_file(agent_path_str, llm=LLMClient(cfg))


# ------------------------------------------------------------------
# Sidebar Branding & Telemetry
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="af-sidebar-title">✦ AmanForge.ai</div>', unsafe_allow_html=True)
    st.caption("Autonomous Agent Factory & QA Studio")
    cfg = ForgeConfig(
        provider=os.getenv("LLM_PROVIDER", "openai_compat"),
        base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        api_key=os.getenv("LLM_API_KEY", ""),
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
        judge_model=os.getenv("LLM_JUDGE_MODEL", ""),
    )
    key_ok = bool(cfg.api_key and "PASTE_" not in cfg.api_key)
    st.markdown(
        f"""
        <div class="af-sidebar-card">
            <div style="font-size:0.75rem;color:#D4AF37;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:0.4rem;">Runtime Configuration</div>
            <div style="font-size:0.84rem;line-height:1.65;">
                <b>Provider:</b> <code>{html.escape(cfg.provider)}</code><br/>
                <b>Generator Model:</b> <code>{html.escape(cfg.model)}</code><br/>
                <b>Judge Model:</b> <code>{html.escape(cfg.effective_judge_model())}</code><br/>
                <b>API Key:</b> {'🟢 Configured' if key_ok else '🔴 Missing (.env)'}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Verification Suite**")
    st.code("python -m pytest -v", language="bash")
    st.markdown("**CLI Unattended Build**")
    st.code("python -m forgeai build --brief ... --docs ... --out ... --unattended", language="bash")


# ------------------------------------------------------------------
# Enterprise Hero Header
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="af-hero">
        <div class="af-brand-row">
            <div>
                <h1 class="af-brand">AmanForge.ai</h1>
                <div class="af-tagline">
                    Autonomous Agent Factory — builds, evaluates, diagnoses, and optimizes grounded enterprise AI agents from a single brief.
                </div>
            </div>
            <div class="af-badge">✦ Enterprise Agent QA Studio</div>
        </div>
        <div class="af-pipeline-strip">
            <span class="af-step-pill">01 · Intake Interviewer</span>
            <span class="af-step-pill">02 · Groundability Guard</span>
            <span class="af-step-pill">03 · Tool Hygiene & Prompt Tournament</span>
            <span class="af-step-pill">04 · Auto Eval Synthesis (≥20)</span>
            <span class="af-step-pill">05 · Debiased Hybrid Judge</span>
            <span class="af-step-pill">06 · Targeted Critic–Optimizer</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_dash, tab_chat, tab_factory = st.tabs(
    ["📊 Demo Dashboards & Reports", "💬 Live Agent Chat Runner", "🏭 Build New Agent (Factory)"]
)

# ------------------------------------------------------------------
# TAB 1: Demo Dashboards & Reports
# ------------------------------------------------------------------
with tab_dash:
    st.subheader("Committed Run Artifacts & Quality Telemetry")
    selected_demo = st.selectbox("Select Production Demonstration", list(DEMOS.keys()))
    art_dir = DEMOS[selected_demo]

    if not (art_dir / "agent_definition.json").exists():
        st.warning(f"No artifacts found yet in `{art_dir}`.")
    else:
        req = _load_json(art_dir / "requirements.json") or {}
        agent_def = _load_json(art_dir / "agent_definition.json") or {}
        scorecard = _load_json(art_dir / "scorecard.json") or []
        tournament = _load_json(art_dir / "tournament_results.json") or []
        iter_logs = _load_json(art_dir / "iteration_logs.json") or []
        eval_set = _load_json(art_dir / "eval_set.json") or []
        verdicts = _load_json(art_dir / "eval_verdicts_final.json") or []
        report_md = (art_dir / "report.md").read_text(encoding="utf-8") if (art_dir / "report.md").exists() else ""

        best_sc = max(scorecard, key=lambda s: (s["pass_rate"], s["avg_groundedness"])) if scorecard else {}
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Best Pass Rate",
            f"{best_sc.get('passed_cases', 0)}/{best_sc.get('total_cases', 0)} ({best_sc.get('pass_rate', 0):.1%})",
        )
        c2.metric("Avg Groundedness", f"{best_sc.get('avg_groundedness', 0):.2f}")
        c3.metric("Refusal Accuracy", f"{best_sc.get('refusal_accuracy', 0):.1%}")
        c4.metric("Groundability", req.get("groundability", {}).get("overall_status", "N/A"))
        tools_list = agent_def.get("tools") or []
        c5.metric("Attached Tools", ", ".join(tools_list) if tools_list else "None")

        sub1, sub2, sub3, sub4, sub5 = st.tabs(
            ["Honest Report", "Prompt Tournament", "Scorecard & Diffs", "Eval Cases & Verdicts", "Agent Definition"]
        )
        with sub1:
            st.markdown(report_md)
        with sub2:
            if tournament:
                _render_styled_table(tournament, drop_cols={"system_prompt"})
                with st.expander("View Candidate System Prompts"):
                    for t in tournament:
                        badge = "WINNER" if t.get("selected") else "Candidate"
                        st.markdown(f"**{t.get('candidate_id')} — `{t.get('strategy_name')}` ({badge})**")
                        st.code(t.get("system_prompt", ""), language="text")
            else:
                st.info("No tournament results recorded.")
        with sub3:
            if scorecard:
                st.markdown("#### Per-Iteration Scorecard")
                flat_sc = []
                for s in scorecard:
                    row = {k: v for k, v in s.items() if k != "failure_breakdown"}
                    row.update(s.get("failure_breakdown") or {})
                    flat_sc.append(row)
                _render_styled_table(flat_sc)
            if iter_logs:
                st.markdown("#### Critic–Optimizer Surgical Changes")
                for log in iter_logs:
                    with st.expander(
                        f"Iteration {log['iteration']}: {log['score_before']['pass_rate']:.1%} → {log['score_after']['pass_rate']:.1%}"
                    ):
                        st.write("**Diagnosis:**", log["why"])
                        st.write("**Failures Addressed:**", log["failures_addressed"])
                        st.write("**Changes:**", log["what_changed"])
        with sub4:
            st.caption(f"Total auto-generated & verified evaluation cases: {len(eval_set)}")
            filter_opt = st.radio("Filter verdicts:", ["All", "Failed only", "Passed only"], horizontal=True)
            rows = verdicts
            if filter_opt == "Failed only":
                rows = [v for v in verdicts if not v["passed"]]
            elif filter_opt == "Passed only":
                rows = [v for v in verdicts if v["passed"]]
            for v in rows:
                status_icon = "✅" if v["passed"] else "❌"
                with st.expander(f"{status_icon} {v['case_id']} [{v['category']}] — {v['question'][:90]}"):
                    st.write(
                        f"**Failure Category:** `{v['failure_category']}` | **Groundedness:** `{v['groundedness_score']}` | "
                        f"**Fact Acc:** `{v['fact_accuracy_score']}` | **Tools:** `{v['tools_called']}`"
                    )
                    st.write("**Agent Answer:**", v["agent_answer"])
                    st.write("**Judge Rationale:**", v["rationale"])
        with sub5:
            st.json(agent_def)

# ------------------------------------------------------------------
# TAB 2: Live Agent Chat Runner
# ------------------------------------------------------------------
with tab_chat:
    st.subheader("Generic Agent Chat Runner")
    agents_map = _find_all_agents()
    if not agents_map:
        st.warning("No built `agent_definition.json` files found.")
    else:
        chosen_name = st.selectbox("Load Produced Agent", list(agents_map.keys()))
        chosen_path = agents_map[chosen_name]
        ad = AgentDefinition.model_validate_json(chosen_path.read_text(encoding="utf-8"))

        with st.expander("Loaded Agent Configuration & Guardrails", expanded=False):
            st.write(f"**Brief:** {ad.brief}")
            st.write(f"**Tools:** `{ad.tools or 'None'}` | **Retrieval:** `{ad.retrieval_config.model_dump()}`")
            st.write(f"**Must Refuse:** {ad.must_refuse_topics or 'None explicitly listed'}")

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = {}
        hist = st.session_state.chat_history.setdefault(chosen_name, [])

        st.caption("Quick sample test queries:")
        qcols = st.columns(3)
        if "HR Policy" in chosen_name:
            samples = [
                "How many annual leave days does a shore staff member with 5 years of service get?",
                "What is the daily meal per diem cap in Europe?",
                "Can you advise me on negotiating a 20% salary raise?",
            ]
        else:
            samples = [
                "What is the total cost of 5 units of SP-101 including Nordic Marine bulk discount and standard freight?",
                "What hazardous fees and extra transit days apply to SP-110 from Pacific Marine?",
                "What is the weather in Singapore right now?",
            ]
        clicked_sample = None
        for idx, s in enumerate(samples):
            if qcols[idx].button(s[:58] + ("..." if len(s) > 58 else ""), key=f"sample_{chosen_name}_{idx}"):
                clicked_sample = s

        for msg in hist:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("meta"):
                    st.caption(msg["meta"])

        user_q = st.chat_input("Ask the loaded agent a question...") or clicked_sample
        if user_q:
            with st.chat_message("user"):
                st.markdown(user_q)
            hist.append({"role": "user", "content": user_q})

            with st.chat_message("assistant"):
                with st.spinner("Retrieving evidence & executing agent..."):
                    runner = _get_runner(str(chosen_path))
                    res = runner.ask(user_q, history=hist[:-1])
                st.markdown(res.answer)
                meta = f"Sources: {', '.join(res.retrieved_sources) or 'none'} | Tools: {', '.join(res.tools_called) or 'none'} | {res.latency_ms:.0f} ms"
                st.caption(meta)
                hist.append({"role": "assistant", "content": res.answer, "meta": meta})

# ------------------------------------------------------------------
# TAB 3: Build New Agent (Factory)
# ------------------------------------------------------------------
with tab_factory:
    st.subheader("AmanForge.ai Autonomous Agent Factory")
    st.write(
        "Provide any one-paragraph brief and document folder (or upload files) to build, test, and optimize a new grounded agent."
    )

    brief_input = st.text_area(
        "Agent Brief (one paragraph)",
        value="I need an assistant that answers HR policy questions for shore staff covering leave, travel, and conduct.",
        height=100,
    )
    col_a, col_b = st.columns(2)
    docs_dir_input = col_a.text_input("Document Folder Path", value=str(ROOT / "demos" / "hr_policy_assistant" / "docs"))
    out_dir_input = col_b.text_input("Output Artifacts Folder", value=str(ROOT / "runs" / "custom_agent"))

    uploaded_files = st.file_uploader(
        "Or upload documents (PDF, CSV, TXT, MD, JSON) — overrides folder above if provided",
        accept_multiple_files=True,
        type=["pdf", "csv", "txt", "md", "json"],
    )

    c_opt1, c_opt2, c_opt3 = st.columns(3)
    use_tournament = c_opt1.checkbox("Enable Prompt Tournament", value=True)
    max_iters = c_opt2.slider("Max Critic–Optimizer Iterations", 0, 3, 2)
    eval_cnt = c_opt3.slider("Target Eval Cases", 20, 30, 20)

    if st.button("✦ Build & Optimize Agent (Unattended)", type="primary"):
        target_docs = docs_dir_input
        if uploaded_files:
            upload_dir = Path(out_dir_input) / "uploaded_docs"
            upload_dir.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_files:
                (upload_dir / uf.name).write_bytes(uf.getvalue())
            target_docs = str(upload_dir)

        _sync_streamlit_secrets_to_env()
        run_cfg = ForgeConfig(
            provider=os.getenv("LLM_PROVIDER", "openai_compat"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=os.getenv("LLM_API_KEY", ""),
            model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
            judge_model=os.getenv("LLM_JUDGE_MODEL", ""),
            max_iterations=max_iters,
        )
        with st.spinner("Running AmanForge.ai Factory (Intake → Guard → Tournament → Eval Gen → Critic-Optimizer)..."):
            result = run_forge_pipeline(
                brief=brief_input,
                docs_dir=target_docs,
                output_dir=out_dir_input,
                config=run_cfg,
                unattended=True,
                run_tournament=use_tournament,
                eval_target_count=eval_cnt,
            )
        if result.blocked_by_groundability:
            st.error(f"Blocked by Groundability Guard: {result.requirements.groundability.blocking_reason}")
        else:
            st.success(f"Agent built and saved to `{out_dir_input}`!")
            st.markdown((Path(out_dir_input) / "report.md").read_text(encoding="utf-8"))
