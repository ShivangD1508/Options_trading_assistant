"""
Configuration file for Options Trading Assistant.
Copy .env.example to .env and fill in your values.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ─── Telegram ───────────────────────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# ─── Robinhood ────────────────────────────────────────────────────────────────
ROBINHOOD_USERNAME = os.getenv("ROBINHOOD_USERNAME", "")
ROBINHOOD_PASSWORD = os.getenv("ROBINHOOD_PASSWORD", "")

# ─── OpenAI ──────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")

# ─── Default watchlist ───────────────────────────────────────────────────────
_wl_env = os.getenv("WATCHLIST", "")
DEFAULT_WATCHLIST = _wl_env.split(",") if _wl_env else ["AAPL", "TSLA", "NVDA", "SPY", "QQQ", "AMZN", "MSFT"]

# ─── Prediction settings ─────────────────────────────────────────────────────
PREDICTION_LOOKBACK_DAYS = 365      # how many days of history to train on
PREDICTION_HORIZON_DAYS = 5         # predict N days ahead
CONFIDENCE_THRESHOLD = 0.60         # minimum confidence to show a signal

# ─── Backtesting defaults ─────────────────────────────────────────────────────
BACKTEST_START = "2022-01-01"
BACKTEST_END = "2024-01-01"
INITIAL_CAPITAL = 10_000            # USD

# ─── Options settings ─────────────────────────────────────────────────────────
RISK_FREE_RATE = 0.05               # 5% annual (approximate US T-bill rate)

# ─── Live agent / risk management ────────────────────────────────────────────
SCAN_INTERVAL_MINUTES = int(os.getenv("SCAN_INTERVAL_MINUTES", "30"))
MAX_POSITION_PCT = float(os.getenv("MAX_POSITION_PCT", "2.0"))       # max % of portfolio per trade
DAILY_LOSS_LIMIT_PCT = float(os.getenv("DAILY_LOSS_LIMIT_PCT", "5.0"))  # halt trading if down this %
APPROVAL_TIMEOUT_MINUTES = int(os.getenv("APPROVAL_TIMEOUT_MINUTES", "10"))
