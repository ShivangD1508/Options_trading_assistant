# 📈 Options Trading Assistant

A personal AI-powered options trading assistant built for learning and semi-automated trading. It combines machine learning price prediction, options strategy recommendations, Robinhood integration, and a GPT-4o reasoning layer — all accessible from a Streamlit web dashboard or a Telegram bot.

> ⚠️ **Disclaimer:** This tool is for educational and personal use only. It does not constitute financial advice. All trades require your explicit approval. Never risk money you cannot afford to lose.

---

## Features

### 🖥️ Web Dashboard (9 Tabs)
| Tab | Description |
|---|---|
| 💼 Portfolio | Live Robinhood equity, P&L, stock & options positions, AI portfolio summary |
| 🤖 Live Agent | Scan watchlist, view AI trade proposals, approve/reject with one click |
| 📊 Market Overview | Price charts, quotes, watchlist snapshot |
| 🧠 AI Prediction | ML model (GradientBoosting) predicts price direction with confidence score |
| 🎯 Options Advisor | Strategy recommendations + Black-Scholes pricer + Greeks calculator |
| 📉 Backtester | Test RSI, MACD, SMA strategies on historical data with equity curve |
| 💬 AI Chat | Ask GPT-4o anything about options, strategies, or your portfolio |
| 📋 Audit Log | Full log of every scan, signal, approval, rejection, and trade |
| 📚 Learn Options | Beginner-friendly guide: calls/puts, Greeks, risk rules, glossary |

### 🤖 Telegram Agent
- Scans your watchlist every 30 minutes during market hours
- Sends trade proposals with full AI explanation to Telegram
- Requires `/yes_TICKER` command to execute — **never trades automatically**
- Supports `/stop`, `/freeze`, `/rules`, `/portfolio`, `/ask`, `/scan`, and more

### 🔒 Strict Safety Rules
Every proposed trade must pass **all** of these before execution:
1. Agent must not be frozen (`AGENT_FROZEN=false`)
2. Ticker must be in your approved `TRADE_WHITELIST`
3. Trade cost must not exceed `MAX_SINGLE_TRADE_USD`
4. Trade must not exceed `MAX_POSITION_PCT` of your portfolio
5. Must not exceed `MAX_TRADES_PER_DAY` for the day
6. Portfolio must not be down more than `DAILY_LOSS_LIMIT_PCT` today
7. Same ticker cannot be traded within `TICKER_COOLDOWN_HOURS`
8. Options selling is blocked by default (`ALLOW_OPTIONS_SELLING=false`)
9. No trading outside market hours (9:30 AM – 4:00 PM ET)
10. Model confidence must exceed `MIN_CONFIDENCE_PCT`
11. **30-second cancel window** after approval before any order is placed

---

## Tech Stack

- **Data:** `yfinance` (Yahoo Finance — free, no API key)
- **ML:** `scikit-learn` GradientBoostingClassifier + technical indicators via `ta`
- **Options Math:** Black-Scholes, Greeks (custom implementation with `scipy`)
- **Backtesting:** Pandas-based engine (RSI, MACD, SMA strategies)
- **Robinhood:** `robin_stocks` (unofficial library — personal use)
- **AI Layer:** OpenAI GPT-4o via `openai` SDK
- **Alerts:** `python-telegram-bot`
- **Dashboard:** `streamlit` + `plotly`
- **Scheduling:** `apscheduler`

---

## Project Structure

```
options-trading-assistant/
├── dashboard.py          # Streamlit web UI (run with: streamlit run dashboard.py)
├── agent.py              # Telegram live trading agent
├── robinhood.py          # Robinhood login, portfolio, order execution
├── rules.py              # Safety rules engine + audit logging
├── llm_advisor.py        # GPT-4o explanations, Q&A, portfolio summary
├── prediction.py         # ML price direction model
├── options_advisor.py    # Strategy recommendations + Black-Scholes + Greeks
├── backtester.py         # Historical strategy backtester
├── market_data.py        # Yahoo Finance data fetching
├── alerts.py             # Telegram alert helpers
├── config.py             # Settings (reads from .env)
├── main.py               # CLI entry point
├── requirements.txt      # Python dependencies
└── logs/                 # Audit log + trade history (git-ignored)
```

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/ShivangD1508/Options_trading_assistant.git
cd Options_trading_assistant
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Create your `.env` file
```bash
cp .env.example .env
```
Then fill in your values (see [Environment Variables](#environment-variables) below).

### 4. Run the dashboard
```bash
streamlit run dashboard.py
```
Open **http://localhost:8501** in your browser.

### 5. (Optional) Run the Telegram agent
```bash
python agent.py
```
On first Robinhood login, you'll be prompted for your MFA code in the terminal.

---

## Environment Variables

Create a `.env` file in the project root:

```env
# ── Robinhood ──────────────────────────────────────────
ROBINHOOD_USERNAME=your_email@example.com
ROBINHOOD_PASSWORD=your_password

# ── OpenAI ─────────────────────────────────────────────
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o

# ── Telegram (optional — for agent.py alerts) ───────────
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id

# ── Watchlist ───────────────────────────────────────────
WATCHLIST=AAPL,TSLA,NVDA,SPY,QQQ,AMZN,MSFT

# ── Safety Rules ────────────────────────────────────────
TRADE_WHITELIST=AAPL,TSLA,NVDA       # only these can be traded
MAX_SINGLE_TRADE_USD=500             # max $ per trade
MAX_POSITION_PCT=2.0                 # max % of portfolio per trade
MAX_TRADES_PER_DAY=3                 # max trades per day
DAILY_LOSS_LIMIT_PCT=5.0             # halt if portfolio down this %
TICKER_COOLDOWN_HOURS=24             # min hours between same ticker
MIN_CONFIDENCE_PCT=65.0              # min ML confidence for a signal

# ── Agent Behaviour ─────────────────────────────────────
LIVE_TRADING=false                   # set true ONLY when ready for real trades
AGENT_FROZEN=false                   # emergency freeze switch
SCAN_INTERVAL_MINUTES=30
APPROVAL_TIMEOUT_MINUTES=10
CANCEL_WINDOW_SECONDS=30

# ── Advanced ─────────────────────────────────────────────
ALLOW_OPTIONS_SELLING=false          # keep false — selling has unlimited risk
ALLOW_EXTENDED_HOURS=false
```

> 🔒 The `.env` file is in `.gitignore` and will **never** be committed.

---

## How the Live Agent Works

```
Every 30 min (market hours)
        ↓
Agent scans watchlist with ML model
        ↓
Strong signal found (e.g. AAPL UP, 74% confidence)
        ↓
All 11 safety rules validated
        ↓
Telegram / Dashboard: trade proposal sent with AI explanation
        ↓
You reply /yes_AAPL (Telegram) or click Approve (Dashboard)
        ↓
All rules re-validated at execution time
        ↓
30-second cancel window (send /cancel_AAPL to abort)
        ↓
Order placed on Robinhood
        ↓
Confirmation sent + audit log updated
```

**The agent NEVER places a trade without your explicit command.**

---

## Telegram Commands

| Command | Description |
|---|---|
| `/yes_TICKER` | Approve a pending trade proposal |
| `/no_TICKER` | Reject a proposal |
| `/cancel_TICKER` | Cancel during the 30s execution window |
| `/scan` | Manually trigger a market scan |
| `/stop` | Immediately halt all scanning and trading |
| `/start` | Resume after a stop |
| `/freeze` | Permanently freeze agent (survives restart) |
| `/status` | Show agent state, mode, pending proposals |
| `/rules` | Show all active safety limits |
| `/portfolio` | Robinhood portfolio + AI commentary |
| `/pending` | List pending trade proposals |
| `/log` | Last 10 audit log entries |
| `/ask <question>` | Ask GPT-4o anything |

---

## Safety Recommendations

1. **Start with `LIVE_TRADING=false`** (paper mode) — get comfortable with the signals before risking real money
2. **Set a small `TRADE_WHITELIST`** — only add tickers you've researched
3. **Keep `MAX_SINGLE_TRADE_USD` low** — start with $100–$200 per trade
4. **Never enable `ALLOW_OPTIONS_SELLING`** until you fully understand assignment risk
5. **Review the Audit Log regularly** to understand every decision the agent makes
6. **Use the Backtester** to validate any strategy before going live

---

## License

MIT — for personal use only. Not affiliated with Robinhood, OpenAI, or any financial institution.
