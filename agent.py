import json, os, time
from datetime import datetime
from bs4 import BeautifulSoup
from ddgs import DDGS
from dotenv import load_dotenv
from google import genai
from google.genai import types
import requests
import yfinance as yf

load_dotenv()

MODEL = "gemini-3.5-flash-lite"     # 一般對話：省額度且快速
DEEP_MODEL = "gemini-4-hydrogen"    # 深度研究模式（/research）：高階推理模型
MEMORY_FILE = "agent_memory.json"
RULES_FILE = "rules.md"
REPORTS_DIR = "reports"

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"facts": [], "preferences": []}

def save_memory(memory):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, ensure_ascii=False, indent=2)

def load_rules():
    if os.path.exists(RULES_FILE):
        with open(RULES_FILE, encoding="utf-8") as f:
            return f.read().strip()
    return ""

# 定義工具
tools = [
    {
        "name": "get_stock_data",
        "description": "查詢真實台股/美股股價、漲跌幅、MA5/MA20/MA60 均線、14日 RSI 與基本面數據。台股請加 .TW 或 .TWO（如 2330.TW），美股直接填代號（如 NVDA）",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "股票代號，例如 2330.TW、0050.TW、NVDA、AAPL"
                }
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "search_web",
        "description": "連上網路搜尋最新資訊與新聞，回傳標題、來源網址與內容摘要",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "搜尋關鍵字"}},
            "required": ["query"]
        }
    },
    {
        "name": "read_webpage",
        "description": "讀取指定網頁 URL 的正文內容，適合在 search_web 找到關鍵新聞後深入閱讀全文",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "要讀取的網頁網址"}
            },
            "required": ["url"]
        }
    },
    {
        "name": "save_file",
        "description": "將研究報告或整理內容儲存到 reports 資料夾內",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "檔案名稱，例如 2330_report.md"},
                "content": {"type": "string"}
            },
            "required": ["filename", "content"]
        }
    },
    {
        "name": "save_memory",
        "description": "將對話中學到的重要資訊與使用者偏好儲存到記憶檔案（請保留舊有項目並加入新項目）",
        "input_schema": {
            "type": "object",
            "properties": {
                "facts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "要記住的事實清單"
                },
                "preferences": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "使用者的偏好設定清單"
                }
            },
            "required": ["facts", "preferences"]
        }
    }
]

gemini_tools = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name=t["name"],
                description=t["description"],
                parameters_json_schema=t["input_schema"]
            )
            for t in tools
        ]
    )
]

def get_stock_data_real(symbol):
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="6mo")
        if hist.empty:
            return f"查無股票代號「{symbol}」的歷史行情資料（台股請嘗試加上 .TW 或 .TWO）。"

        close = hist["Close"]
        latest_date = hist.index[-1].strftime("%Y-%m-%d")
        latest_close = float(close.iloc[-1])

        def pct_change(days):
            if len(close) > days:
                prev = float(close.iloc[-1 - days])
                return round((latest_close - prev) / prev * 100, 2) if prev else None
            return None

        ma5 = round(float(close.tail(5).mean()), 2) if len(close) >= 5 else None
        ma20 = round(float(close.tail(20).mean()), 2) if len(close) >= 20 else None
        ma60 = round(float(close.tail(60).mean()), 2) if len(close) >= 60 else None

        # 14 日 RSI 計算
        rsi14 = None
        if len(close) >= 15:
            delta = close.diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            last_loss = float(loss.iloc[-1])
            last_gain = float(gain.iloc[-1])
            if last_loss == 0:
                rsi14 = 100.0 if last_gain > 0 else 50.0
            else:
                rs = last_gain / last_loss
                rsi14 = round(100 - (100 / (1 + rs)), 2)

        latest_vol = int(hist["Volume"].iloc[-1])
        avg_vol20 = int(hist["Volume"].tail(20).mean()) if len(hist) >= 20 else None

        info = {}
        try:
            info = ticker.info or {}
        except Exception:
            info = {}

        data = {
            "symbol": symbol,
            "name": info.get("shortName") or info.get("longName") or symbol,
            "currency": info.get("currency"),
            "latest_date": latest_date,
            "latest_close": round(latest_close, 2),
            "change_1d_pct": pct_change(1),
            "change_5d_pct": pct_change(5),
            "change_20d_pct": pct_change(20),
            "change_60d_pct": pct_change(60),
            "ma5": ma5,
            "ma20": ma20,
            "ma60": ma60,
            "rsi14": rsi14,
            "latest_volume": latest_vol,
            "avg_volume_20d": avg_vol20,
            "trailing_pe": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "market_cap": info.get("marketCap"),
            "dividend_yield": info.get("dividendYield"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
        }
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as exc:
        return f"查詢股票資料失敗（{symbol}）：{exc}"

def search_web_real(query, max_results=5):
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return f"找不到關於「{query}」的網路搜尋結果。"
        lines = []
        for i, item in enumerate(results, 1):
            title = item.get("title", "")
            href = item.get("href", "")
            body = item.get("body", "")
            lines.append(f"{i}. {title}\n   來源：{href}\n   摘要：{body}")
        return "\n\n".join(lines)
    except Exception as exc:
        return f"網路搜尋失敗：{exc}"

def read_webpage_real(url, max_chars=5000):
    try:
        resp = requests.get(
            url,
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or resp.encoding
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
            tag.decompose()
        lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
        text = "\n".join(lines)
        if not text:
            return "網頁沒有可讀取的文字內容。"
        if len(text) > max_chars:
            text = text[:max_chars] + "\n...(內容過長，已截斷)"
        return text
    except Exception as exc:
        return f"讀取網頁失敗（{url}）：{exc}"

def execute_tool(name, input_data):
    if name == "get_stock_data":
        return get_stock_data_real(input_data["symbol"])
    elif name == "search_web":
        return search_web_real(input_data["query"])
    elif name == "read_webpage":
        return read_webpage_real(input_data["url"])
    elif name == "save_file":
        os.makedirs(REPORTS_DIR, exist_ok=True)
        safe_name = os.path.basename(input_data["filename"]) or "report.md"
        target_path = os.path.join(REPORTS_DIR, safe_name)
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(input_data["content"])
        return f"檔案已儲存：{target_path}"
    elif name == "save_memory":
        save_memory({
            "facts": input_data.get("facts", []),
            "preferences": input_data.get("preferences", []),
        })
        return "記憶已更新並儲存"
    return f"未知的工具：{name}"

def create_client():
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("請先在 .env 檔案中設定有效的 GEMINI_API_KEY。")
    return genai.Client(api_key=api_key)

def get_stock_history_df(symbol, period="6mo"):
    try:
        hist = yf.Ticker(symbol).history(period=period)
        if hist.empty:
            return hist
        df = hist[["Close"]].rename(columns={"Close": "收盤價"})
        df["MA5"] = df["收盤價"].rolling(5).mean()
        df["MA20"] = df["收盤價"].rolling(20).mean()
        df["MA60"] = df["收盤價"].rolling(60).mean()
        return df
    except Exception:
        return yf.Ticker(symbol).history(period="1d").iloc[0:0]

def generate_with_fallback(client, model, contents, config, fallback_models=("gemini-4-hydrogen", "gemini-3.5-flash", "gemini-3.5-flash-lite")):
    candidates = [model] + [m for m in fallback_models if m != model]
    last_exc = None
    for idx, current_model in enumerate(candidates):
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=current_model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if "503" in msg or "429" in msg or "UNAVAILABLE" in msg:
                    if attempt == 0:
                        time.sleep(2)
                        continue
                    if idx + 1 < len(candidates):
                        print(f"  [提示] {current_model} 暫時忙碌，自動切換備援模型 {candidates[idx + 1]}...", flush=True)
                        break
                raise
    raise last_exc

# Agent 迴圈
def run_agent(
    goal,
    max_steps=12,
    client=None,
    contents=None,
    model=MODEL,
    thinking_level=types.ThinkingLevel.LOW,
    on_step=None,
):
    if client is None:
        client = create_client()

    memory = load_memory()
    rules = load_rules()
    today = datetime.now().strftime("%Y-%m-%d")
    system_prompt = f"""你是一個使用繁體中文的專業 AI 研究助理，協助使用者處理日常任務與股市研究。
今天日期：{today}

長期記憶：
{json.dumps(memory, ensure_ascii=False)}

工作規範：
{rules}

補充原則：
- 如果在對話中學到使用者的姓名、偏好或重要長期資訊，請使用 save_memory 工具儲存（務必保留原有記憶再加上新內容）。
- 若需要進行多步驟研究，請先取得真實數據，再搜尋最新消息與閱讀文章，最後再整合結論。"""

    if contents is None:
        contents = []
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=goal)]))

    for step in range(max_steps):
        response = generate_with_fallback(
            client,
            model,
            contents,
            types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=gemini_tools,
                thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
                max_output_tokens=8192
            ),
        )

        # 如果沒有工具呼叫，任務完成
        if not response.function_calls:
            if response.candidates and response.candidates[0].content:
                contents.append(response.candidates[0].content)
            return response.text or ""

        # 執行工具呼叫
        contents.append(response.candidates[0].content)
        tool_results = []
        for fc in response.function_calls:
            args = dict(fc.args or {})
            print(f"  [Step {step + 1}] 呼叫工具：{fc.name}({json.dumps(args, ensure_ascii=False)})", flush=True)
            if on_step:
                on_step(step + 1, fc.name, args)
            result = execute_tool(fc.name, args)
            tool_results.append(
                types.Part.from_function_response(
                    name=fc.name,
                    response={"result": result},
                    id=fc.id
                )
            )
        contents.append(types.Content(role="user", parts=tool_results))

    return "已達到最大步數限制"

def chat():
    client = create_client()
    history = []
    print("=== AI Agent 深度研究版已啟動 ===")
    print("一般對話：直接輸入問題")
    print("深度研究：輸入 /research 2330.TW（或 /研究 主題）")
    print("離開程式：輸入 exit 或 quit")

    while True:
        try:
            user_input = input("\n你：").lstrip("\ufeff").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已結束對話。")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"} or user_input == "離開":
            print("再見！")
            break

        try:
            if user_input.startswith("/research ") or user_input.startswith("/研究 "):
                topic = user_input.split(" ", 1)[1].strip()
                print(f"[深度研究模式] 使用 {DEEP_MODEL} (Thinking: MEDIUM) 研究「{topic}」中...", flush=True)
                goal = (
                    f"請對「{topic}」進行深度研究：\n"
                    "1. 若為股票標的，先用 get_stock_data 取得最新價格、均線、RSI 與基本面數據。\n"
                    "2. 用 search_web 搜尋最新財報、法說會或產業新聞，並挑 1~2 篇重點文章用 read_webpage 讀內文。\n"
                    "3. 依工作規範整理完整報告，並用 save_file 存成 Markdown 檔案（檔名請含標的或主題與日期）。"
                )
                try:
                    reply = run_agent(
                        goal,
                        max_steps=15,
                        client=client,
                        contents=history,
                        model=DEEP_MODEL,
                        thinking_level=types.ThinkingLevel.MEDIUM,
                    )
                except Exception as deep_exc:
                    print(f"  [提示] {DEEP_MODEL} 無法使用或受限（{deep_exc}），自動切換回 {MODEL} (Thinking: MEDIUM)...", flush=True)
                    reply = run_agent(
                        goal,
                        max_steps=15,
                        client=client,
                        contents=history,
                        model=MODEL,
                        thinking_level=types.ThinkingLevel.MEDIUM,
                    )
            else:
                reply = run_agent(user_input, client=client, contents=history)

            print(f"\nAgent：{reply}")
        except Exception as exc:
            print(f"\n[錯誤] 執行失敗：{exc}")

if __name__ == "__main__":
    chat()
