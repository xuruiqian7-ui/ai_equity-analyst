import json
import os
import streamlit as st
from google.genai import types

import agent

st.set_page_config(
    page_title="AI 股市與事務研究助理",
    page_icon="📈",
    layout="wide",
)

def sync_streamlit_secrets():
    try:
        for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "APP_PASSWORD"):
            if key in st.secrets and st.secrets[key]:
                os.environ[key] = str(st.secrets[key]).strip()
    except Exception:
        pass

sync_streamlit_secrets()

def check_password():
    required_password = os.environ.get("APP_PASSWORD", "").strip()
    if not required_password:
        return True
    if st.session_state.get("authenticated"):
        return True

    st.title("🔒 AI 股市與事務研究助理")
    st.caption("此公開網站已啟用密碼保護，請輸入訪問密碼後繼續。")
    pwd = st.text_input("訪問密碼", type="password")
    if st.button("登入", type="primary"):
        if pwd == required_password:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("密碼錯誤，請再試一次。")
    return False

if not check_password():
    st.stop()

def list_reports():
    if not os.path.exists(agent.REPORTS_DIR):
        return []
    files = [f for f in os.listdir(agent.REPORTS_DIR) if f.endswith(".md")]
    return sorted(files, reverse=True)

def build_research_goal(topic):
    return (
        f"請對「{topic}」進行深度研究：\n"
        "1. 若為股票標的，先用 get_stock_data 取得最新價格、均線、RSI 與基本面數據。\n"
        "2. 用 search_web 搜尋最新財報、法說會或產業新聞，並挑 1~2 篇重點文章用 read_webpage 讀內文。\n"
        "3. 依工作規範整理完整報告，並用 save_file 存成 Markdown 檔案（檔名請含標的或主題與日期）。"
    )

# 初始化 Session State
if "client" not in st.session_state:
    try:
        st.session_state.client = agent.create_client()
        st.session_state.client_error = None
    except Exception as exc:
        st.session_state.client = None
        st.session_state.client_error = str(exc)

if "gemini_history" not in st.session_state:
    st.session_state.gemini_history = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chart_symbol" not in st.session_state:
    st.session_state.chart_symbol = "2330.TW"
if "selected_report" not in st.session_state:
    reports = list_reports()
    st.session_state.selected_report = reports[0] if reports else None

# 左側邊欄：模式切換、長期記憶、報告清單
with st.sidebar:
    st.title("🤖 AI 研究助理")
    mode = st.radio(
        "選擇執行模式",
        ["💬 一般對話（快速）", "🔬 深度研究（多步驟查證）"],
        index=0,
    )

    if st.button("🗑️ 清空本次對話畫面", use_container_width=True):
        st.session_state.gemini_history = []
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("🧠 長期記憶")
    memory = agent.load_memory()
    facts = memory.get("facts", [])
    prefs = memory.get("preferences", [])
    if not facts and not prefs:
        st.caption("目前尚無長期記憶，可在對話中請我記住你的偏好。")
    else:
        if facts:
            st.markdown("**已記住的事實：**")
            for item in facts:
                st.markdown(f"- {item}")
        if prefs:
            st.markdown("**你的偏好設定：**")
            for item in prefs:
                st.markdown(f"- {item}")

    st.divider()
    st.subheader("📁 已儲存的研究報告")
    reports = list_reports()
    if reports:
        chosen = st.selectbox("選擇報告", reports, index=0)
        st.session_state.selected_report = chosen
    else:
        st.caption("目前還沒有報告，使用「深度研究」後會自動儲存在這裡。")

if st.session_state.client_error:
    st.error(f"初始化失敗：{st.session_state.client_error}")
    st.stop()

st.title("📈 AI 股市與事務研究助理")
st.caption("支援真實股價與技術指標（yfinance）、即時網路搜尋（ddgs）、網頁閱讀與長期記憶")

tab_chat, tab_chart, tab_reports = st.tabs(["💬 對話與研究", "📊 股價與均線圖表", "📄 研究報告檢視"])

# 分頁 1：聊天與深度研究
with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("steps"):
                with st.expander(f"查看執行過程（共 {len(msg['steps'])} 次工具呼叫）", expanded=False):
                    for s in msg["steps"]:
                        st.markdown(f"- {s}")
            st.markdown(msg["content"])

    prompt = st.chat_input("輸入問題，或切換「深度研究」輸入股票代號（如 2330.TW、NVDA）...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        use_deep = mode.startswith("🔬") or prompt.startswith("/research ") or prompt.startswith("/研究 ")
        if prompt.startswith("/research ") or prompt.startswith("/研究 "):
            topic = prompt.split(" ", 1)[1].strip()
            goal = build_research_goal(topic)
        elif use_deep:
            goal = build_research_goal(prompt)
        else:
            goal = prompt

        selected_model = agent.DEEP_MODEL if use_deep else agent.MODEL
        thinking_level = types.ThinkingLevel.MEDIUM if use_deep else types.ThinkingLevel.LOW
        max_steps = 15 if use_deep else 10

        step_logs = []
        with st.chat_message("assistant"):
            with st.status(
                f"正在思考與執行（模型：{selected_model}）..." if use_deep else "正在思考...",
                expanded=use_deep,
            ) as status_box:
                def on_step(step_num, tool_name, args):
                    text = f"**Step {step_num}**：呼叫 `{tool_name}` — `{json.dumps(args, ensure_ascii=False)}`"
                    step_logs.append(text)
                    st.write(text)
                    if tool_name == "get_stock_data" and "symbol" in args:
                        st.session_state.chart_symbol = args["symbol"]
                    if tool_name == "save_file" and "filename" in args:
                        st.session_state.selected_report = os.path.basename(args["filename"])

                try:
                    reply = agent.run_agent(
                        goal,
                        max_steps=max_steps,
                        client=st.session_state.client,
                        contents=st.session_state.gemini_history,
                        model=selected_model,
                        thinking_level=thinking_level,
                        on_step=on_step,
                    )
                    status_box.update(
                        label=f"完成（共呼叫 {len(step_logs)} 次工具）" if step_logs else "完成回覆",
                        state="complete",
                        expanded=False,
                    )
                except Exception as exc:
                    status_box.update(label="執行發生錯誤", state="error", expanded=True)
                    reply = f"執行失敗：{exc}"

            st.markdown(reply)

        st.session_state.messages.append({
            "role": "assistant",
            "content": reply,
            "steps": step_logs,
        })

# 分頁 2：互動股價與均線圖表
with tab_chart:
    col1, col2 = st.columns([2, 1])
    with col1:
        symbol_input = st.text_input(
            "股票代號（台股請加 .TW 或 .TWO，美股直接輸入代號）",
            value=st.session_state.chart_symbol,
        ).strip()
    with col2:
        period = st.selectbox("時間區間", ["1mo", "3mo", "6mo", "1y"], index=2)

    if symbol_input:
        st.session_state.chart_symbol = symbol_input
        df = agent.get_stock_history_df(symbol_input, period=period)
        if df.empty:
            st.warning(f"找不到 `{symbol_input}` 的股價資料，請確認代號是否正確（台股請加上 `.TW` 或 `.TWO`）。")
        else:
            latest = float(df["收盤價"].iloc[-1])
            prev = float(df["收盤價"].iloc[-2]) if len(df) >= 2 else latest
            diff = latest - prev
            pct = (diff / prev * 100) if prev else 0.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("最新收盤價", f"{latest:,.2f}", f"{diff:+.2f} ({pct:+.2f}%)")
            m2.metric("MA5（5日均線）", f"{df['MA5'].iloc[-1]:,.2f}" if df["MA5"].notna().iloc[-1] else "-")
            m3.metric("MA20（月均線）", f"{df['MA20'].iloc[-1]:,.2f}" if df["MA20"].notna().iloc[-1] else "-")
            m4.metric("MA60（季均線）", f"{df['MA60'].iloc[-1]:,.2f}" if df["MA60"].notna().iloc[-1] else "-")

            st.line_chart(df, use_container_width=True)

# 分頁 3：研究報告檢視
with tab_reports:
    reports = list_reports()
    if not reports:
        st.info("目前 `reports/` 資料夾內還沒有報告。請到「💬 對話與研究」使用深度研究模式產生一份報告！")
    else:
        default_idx = reports.index(st.session_state.selected_report) if st.session_state.selected_report in reports else 0
        report_name = st.selectbox("選擇要閱讀的報告檔案", reports, index=default_idx, key="report_viewer_select")
        report_path = os.path.join(agent.REPORTS_DIR, report_name)
        with open(report_path, encoding="utf-8") as f:
            report_content = f.read()

        st.download_button(
            label="⬇️ 下載此報告 (.md)",
            data=report_content,
            file_name=report_name,
            mime="text/markdown",
        )
        st.divider()
        st.markdown(report_content)
