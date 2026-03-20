"""
rules.py
Strict safety ruleset for the Options Trading Agent.

PRINCIPLE: The agent is READ-ONLY by default.
It can scan, analyze, and suggest — but it CANNOT execute
any trade, order, or Robinhood action without an explicit
user command (/yes_TICKER) for EACH individual trade.

All rules are enforced as hard gates. If any rule fails,
the trade is blocked and the user is notified why.
"""
import os
import json
import logging
from datetime import datetime, date, timedelta
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# ─── Audit log path ───────────────────────────────────────────────────────────
AUDIT_LOG_PATH = Path("logs/audit.log")
AUDIT_LOG_PATH.parent.mkdir(exist_ok=True)

TRADE_HISTORY_PATH = Path("logs/trade_history.json")

# ─── Rule configuration (all overridable via .env) ───────────────────────────

# Hard kill switch — set to "true" in .env to freeze ALL agent actions
AGENT_FROZEN = os.getenv("AGENT_FROZEN", "false").lower() == "true"

# Tickers the agent is allowed to TRADE (not just scan)
# e.g. TRADE_WHITELIST=AAPL,TSLA,NVDA
_wl = os.getenv("TRADE_WHITELIST", "")
TRADE_WHITELIST: list[str] = [t.strip().upper() for t in _wl.split(",") if t.strip()] if _wl else []

# Maximum USD value per single trade
MAX_SINGLE_TRADE_USD = float(os.getenv("MAX_SINGLE_TRADE_USD", "500"))

# Maximum % of portfolio per trade
MAX_POSITION_PCT = float(os.getenv("MAX_POSITION_PCT", "2.0"))

# Maximum number of trades allowed per calendar day
MAX_TRADES_PER_DAY = int(os.getenv("MAX_TRADES_PER_DAY", "3"))

# Halt trading if portfolio drops more than this % today
DAILY_LOSS_LIMIT_PCT = float(os.getenv("DAILY_LOSS_LIMIT_PCT", "5.0"))

# Minimum hours before the same ticker can be traded again
TICKER_COOLDOWN_HOURS = int(os.getenv("TICKER_COOLDOWN_HOURS", "24"))

# Allow options selling (covered calls, cash-secured puts etc.)
# OFF by default — buying only for beginners
ALLOW_OPTIONS_SELLING = os.getenv("ALLOW_OPTIONS_SELLING", "false").lower() == "true"

# Allow pre-market / after-hours trading
ALLOW_EXTENDED_HOURS = os.getenv("ALLOW_EXTENDED_HOURS", "false").lower() == "true"

# Seconds to wait after echoing trade details before executing (cancel window)
CANCEL_WINDOW_SECONDS = int(os.getenv("CANCEL_WINDOW_SECONDS", "30"))

# Minimum model confidence required to even surface a signal
MIN_CONFIDENCE_PCT = float(os.getenv("MIN_CONFIDENCE_PCT", "65.0"))


# ─── Rule violation exception ─────────────────────────────────────────────────

class RuleViolation(Exception):
    """Raised when a trade or action violates a safety rule."""
    pass


# ─── Audit log ────────────────────────────────────────────────────────────────

def audit(event: str, details: dict = None):
    """
    Write an immutable audit entry. Every scan, suggestion, approval,
    rejection, and execution is logged here with a timestamp.
    """
    entry = {
        "timestamp": datetime.now().isoformat(),
        "event": event,
        "details": details or {},
    }
    with open(AUDIT_LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")
    logger.info(f"AUDIT | {event} | {details}")


# ─── Trade history (today's executed trades) ──────────────────────────────────

def _load_trade_history() -> list:
    if not TRADE_HISTORY_PATH.exists():
        return []
    with open(TRADE_HISTORY_PATH) as f:
        return json.load(f)


def _save_trade_history(history: list):
    with open(TRADE_HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)


def record_trade(ticker: str, action: str, details: dict):
    """Record a successfully executed trade."""
    history = _load_trade_history()
    history.append({
        "date": date.today().isoformat(),
        "timestamp": datetime.now().isoformat(),
        "ticker": ticker,
        "action": action,
        **details,
    })
    _save_trade_history(history)
    audit("TRADE_EXECUTED", {"ticker": ticker, "action": action, **details})


def get_todays_trade_count() -> int:
    """Count how many trades have been executed today."""
    today = date.today().isoformat()
    return sum(1 for t in _load_trade_history() if t.get("date") == today)


def get_last_trade_time(ticker: str) -> datetime | None:
    """Return the timestamp of the last trade for a ticker, or None."""
    trades = [t for t in _load_trade_history() if t.get("ticker") == ticker]
    if not trades:
        return None
    return datetime.fromisoformat(trades[-1]["timestamp"])


# ─── Rule gates ───────────────────────────────────────────────────────────────

def check_agent_not_frozen():
    """Rule 1: Hard kill switch."""
    if AGENT_FROZEN:
        raise RuleViolation(
            "🛑 Agent is FROZEN. Set AGENT_FROZEN=false in .env to resume."
        )


def check_ticker_whitelisted(ticker: str):
    """Rule 2: Ticker must be in the trade whitelist."""
    if not TRADE_WHITELIST:
        raise RuleViolation(
            f"🛑 TRADE_WHITELIST is empty. Add tickers to .env before trading.\n"
            f"Example: TRADE_WHITELIST=AAPL,TSLA,NVDA"
        )
    if ticker.upper() not in TRADE_WHITELIST:
        raise RuleViolation(
            f"🛑 {ticker} is not in your trade whitelist.\n"
            f"Current whitelist: {', '.join(TRADE_WHITELIST)}\n"
            f"Add it to TRADE_WHITELIST in .env to allow trading it."
        )


def check_position_size(estimated_cost: float, portfolio_equity: float):
    """Rule 3: Position size limits."""
    pct_of_portfolio = (estimated_cost / portfolio_equity * 100) if portfolio_equity else 100

    if estimated_cost > MAX_SINGLE_TRADE_USD:
        raise RuleViolation(
            f"🛑 Trade cost ${estimated_cost:.0f} exceeds max single trade limit of ${MAX_SINGLE_TRADE_USD:.0f}.\n"
            f"Adjust MAX_SINGLE_TRADE_USD in .env to change this limit."
        )

    if pct_of_portfolio > MAX_POSITION_PCT:
        raise RuleViolation(
            f"🛑 Trade is {pct_of_portfolio:.1f}% of your portfolio, "
            f"exceeding the {MAX_POSITION_PCT}% limit.\n"
            f"Reduce trade size or adjust MAX_POSITION_PCT in .env."
        )


def check_daily_trade_limit():
    """Rule 4: Daily trade count limit."""
    count = get_todays_trade_count()
    if count >= MAX_TRADES_PER_DAY:
        raise RuleViolation(
            f"🛑 Daily trade limit reached ({count}/{MAX_TRADES_PER_DAY} trades today).\n"
            f"Adjust MAX_TRADES_PER_DAY in .env or wait until tomorrow."
        )


def check_daily_loss_limit(day_return_pct: float):
    """Rule 5: Daily loss limit."""
    if day_return_pct <= -abs(DAILY_LOSS_LIMIT_PCT):
        raise RuleViolation(
            f"🛑 Daily loss limit hit! Portfolio is down {day_return_pct:.2f}% today.\n"
            f"Trading halted for the day. Limit: -{DAILY_LOSS_LIMIT_PCT}%.\n"
            f"Adjust DAILY_LOSS_LIMIT_PCT in .env if needed."
        )


def check_ticker_cooldown(ticker: str):
    """Rule 6: Same ticker cooldown period."""
    last = get_last_trade_time(ticker)
    if last:
        elapsed_hours = (datetime.now() - last).total_seconds() / 3600
        if elapsed_hours < TICKER_COOLDOWN_HOURS:
            hours_left = TICKER_COOLDOWN_HOURS - elapsed_hours
            raise RuleViolation(
                f"🛑 {ticker} is in cooldown. Last traded {elapsed_hours:.1f}h ago.\n"
                f"Cooldown period: {TICKER_COOLDOWN_HOURS}h. "
                f"Available again in {hours_left:.1f}h.\n"
                f"Adjust TICKER_COOLDOWN_HOURS in .env to change this."
            )


def check_no_options_selling(action: str):
    """Rule 7: No options selling unless explicitly unlocked."""
    sell_actions = ["SELL CALL", "SELL PUT", "sell_call", "sell_put"]
    if not ALLOW_OPTIONS_SELLING and any(a in action.upper() for a in ["SELL CALL", "SELL PUT"]):
        raise RuleViolation(
            "🛑 Options selling is disabled for safety.\n"
            "Selling options can result in losses exceeding your investment.\n"
            "Set ALLOW_OPTIONS_SELLING=true in .env only if you understand the risks."
        )


def check_market_hours():
    """Rule 8: No trading outside regular market hours."""
    if ALLOW_EXTENDED_HOURS:
        return
    now = datetime.now()
    if now.weekday() >= 5:
        raise RuleViolation("🛑 Market is closed (weekend). No trading on weekends.")
    market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
    if not (market_open <= now <= market_close):
        raise RuleViolation(
            f"🛑 Outside market hours (9:30 AM – 4:00 PM ET).\n"
            f"Current time: {now.strftime('%H:%M')} ET.\n"
            f"Set ALLOW_EXTENDED_HOURS=true in .env to allow pre/after-hours."
        )


def check_confidence(confidence_pct: float):
    """Rule 9: Minimum model confidence to surface a signal."""
    if confidence_pct < MIN_CONFIDENCE_PCT:
        raise RuleViolation(
            f"🛑 Signal confidence {confidence_pct:.1f}% is below minimum {MIN_CONFIDENCE_PCT}%.\n"
            f"Adjust MIN_CONFIDENCE_PCT in .env."
        )


# ─── Master pre-trade check ───────────────────────────────────────────────────

def validate_trade(
    ticker: str,
    action: str,
    estimated_cost: float,
    portfolio_equity: float,
    day_return_pct: float,
    confidence_pct: float,
) -> dict:
    """
    Run ALL rules against a proposed trade.
    Raises RuleViolation with a human-readable message if any rule fails.
    Returns a summary dict if all rules pass.

    This is the SINGLE gate that every trade must pass through before execution.
    """
    audit("PRE_TRADE_CHECK", {
        "ticker": ticker,
        "action": action,
        "estimated_cost": estimated_cost,
        "confidence_pct": confidence_pct,
    })

    check_agent_not_frozen()
    check_market_hours()
    check_ticker_whitelisted(ticker)
    check_daily_loss_limit(day_return_pct)
    check_daily_trade_limit()
    check_ticker_cooldown(ticker)
    check_position_size(estimated_cost, portfolio_equity)
    check_no_options_selling(action)
    check_confidence(confidence_pct)

    audit("PRE_TRADE_PASSED", {"ticker": ticker, "action": action})

    return {
        "ticker": ticker,
        "action": action,
        "estimated_cost": estimated_cost,
        "rules_passed": True,
        "trades_today": get_todays_trade_count(),
        "trades_remaining_today": MAX_TRADES_PER_DAY - get_todays_trade_count(),
    }


def format_rules_summary() -> str:
    """Return a human-readable summary of all current rules."""
    whitelist_str = ", ".join(TRADE_WHITELIST) if TRADE_WHITELIST else "⚠️ NONE SET — trading disabled"
    return (
        "🔒 *Active Safety Rules*\n\n"
        f"🛑 Kill switch       : {'FROZEN' if AGENT_FROZEN else 'OFF (normal)'}\n"
        f"📋 Trade whitelist   : {whitelist_str}\n"
        f"💰 Max trade size    : ${MAX_SINGLE_TRADE_USD:.0f} / {MAX_POSITION_PCT}% of portfolio\n"
        f"📅 Max trades/day    : {MAX_TRADES_PER_DAY}\n"
        f"📉 Daily loss limit  : -{DAILY_LOSS_LIMIT_PCT}%\n"
        f"⏳ Ticker cooldown   : {TICKER_COOLDOWN_HOURS}h between same ticker\n"
        f"📊 Min confidence    : {MIN_CONFIDENCE_PCT}%\n"
        f"🚫 Options selling   : {'ALLOWED' if ALLOW_OPTIONS_SELLING else 'BLOCKED'}\n"
        f"🌙 Extended hours    : {'ALLOWED' if ALLOW_EXTENDED_HOURS else 'BLOCKED'}\n"
        f"⏱️ Cancel window     : {CANCEL_WINDOW_SECONDS}s after approval\n\n"
        f"Trades today        : {get_todays_trade_count()}/{MAX_TRADES_PER_DAY}\n"
        f"Audit log           : {AUDIT_LOG_PATH}"
    )
