"""
agent.py
Live Trading Agent — scans the market, sends Telegram alerts with
AI explanations, and waits for your approval before executing trades.

STRICT RULES — the agent CANNOT:
  ✗ Execute any trade without an explicit /yes_TICKER command
  ✗ Trade tickers not in TRADE_WHITELIST
  ✗ Trade more than MAX_TRADES_PER_DAY per day
  ✗ Risk more than MAX_SINGLE_TRADE_USD or MAX_POSITION_PCT per trade
  ✗ Trade when portfolio is down more than DAILY_LOSS_LIMIT_PCT today
  ✗ Trade the same ticker within TICKER_COOLDOWN_HOURS
  ✗ Sell options (unless ALLOW_OPTIONS_SELLING=true)
  ✗ Trade outside market hours (unless ALLOW_EXTENDED_HOURS=true)
  ✗ Do anything when AGENT_FROZEN=true

The agent CAN only:
  ✓ Scan and analyze (read-only)
  ✓ Send suggestions to Telegram
  ✓ Execute a trade ONLY after /yes_TICKER AND all rules pass
  ✓ Answer questions via /ask
"""
import os
import asyncio
import logging
from datetime import datetime, timedelta

from telegram import Update, Bot
from telegram.ext import (
    ApplicationBuilder, CommandHandler, MessageHandler,
    filters, ContextTypes,
)
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from market_data import get_quote, get_options_chain
from prediction import train_model, predict_next
from options_advisor import recommend_strategy, find_good_strikes
from robinhood import (
    login as rh_login, get_portfolio, get_positions,
    get_options_positions, buy_option, buy_stock,
    is_market_open, get_todays_pnl,
)
from llm_advisor import explain_signal, answer_question, summarize_portfolio, evaluate_trade_risk
from rules import (
    validate_trade, record_trade, format_rules_summary,
    RuleViolation, audit, check_agent_not_frozen,
    get_todays_trade_count, MAX_TRADES_PER_DAY,
    CANCEL_WINDOW_SECONDS, MIN_CONFIDENCE_PCT,
)
from config import (
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID,
    DEFAULT_WATCHLIST, SCAN_INTERVAL_MINUTES,
    APPROVAL_TIMEOUT_MINUTES, PREDICTION_HORIZON_DAYS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

LIVE_TRADING = os.getenv("LIVE_TRADING", "false").lower() == "true"

# ─── State ────────────────────────────────────────────────────────────────────
_pending_approvals: dict = {}   # { ticker: { trade, pred, strategies, expires_at } }
_agent_stopped: bool = False    # runtime stop flag (reset on restart)


# ─── Core scan logic ──────────────────────────────────────────────────────────

async def scan_and_signal():
    """
    Scan the watchlist for signals. For each strong signal, validate ALL
    rules and send a Telegram proposal. Agent does nothing else.
    """
    global _agent_stopped

    # Runtime stop check
    if _agent_stopped:
        logger.info("Agent is stopped — skipping scan.")
        return

    # .env freeze check
    try:
        check_agent_not_frozen()
    except RuleViolation as e:
        logger.warning(str(e))
        return

    if not is_market_open():
        logger.info("Market closed — skipping scan.")
        return

    audit("SCAN_START", {"watchlist": DEFAULT_WATCHLIST})

    # Fetch portfolio for risk checks
    try:
        portfolio = get_portfolio()
        pnl = get_todays_pnl()
    except Exception as e:
        logger.error(f"Robinhood portfolio fetch failed: {e}")
        portfolio = {"equity": 0, "buying_power": 0}
        pnl = {"day_return_pct": 0}

    equity = portfolio.get("equity", 0)
    day_return_pct = pnl.get("day_return_pct", 0)

    signals_found = 0

    for ticker in DEFAULT_WATCHLIST:
        try:
            logger.info(f"Scanning {ticker}...")
            trained = train_model(ticker, horizon=PREDICTION_HORIZON_DAYS)
            pred = predict_next(ticker, trained_result=trained)

            if pred["confidence"] < MIN_CONFIDENCE_PCT:
                logger.info(f"{ticker}: confidence {pred['confidence']}% below threshold — skip.")
                continue

            strategies = recommend_strategy(pred, iv_percentile=50)
            if not strategies:
                continue

            strikes_data = find_good_strikes(ticker, pred["direction"])
            best_strike = None
            estimated_cost = 0
            if "suggested_strikes" in strikes_data and strikes_data["suggested_strikes"]:
                best = strikes_data["suggested_strikes"][0]
                best_strike = best
                estimated_cost = round(best.get("lastPrice", best.get("ask", 0)) * 100, 2)

            option_type = "call" if pred["direction"] == "UP" else "put"
            action = f"BUY {option_type.upper()}"

            # ── Pre-validate rules BEFORE sending proposal ────────────────────
            try:
                rule_result = validate_trade(
                    ticker=ticker,
                    action=action,
                    estimated_cost=estimated_cost,
                    portfolio_equity=equity,
                    day_return_pct=day_return_pct,
                    confidence_pct=pred["confidence"],
                )
            except RuleViolation as e:
                logger.info(f"{ticker} blocked by rule: {e}")
                audit("SIGNAL_BLOCKED", {"ticker": ticker, "reason": str(e)})
                continue

            trade_proposal = {
                "ticker": ticker,
                "direction": pred["direction"],
                "option_type": option_type,
                "action": action,
                "strategy": strategies[0]["name"],
                "expiry": strikes_data.get("expiry", ""),
                "strike": best_strike.get("strike") if best_strike else None,
                "estimated_cost": estimated_cost,
                "confidence": pred["confidence"],
                "dry_run": not LIVE_TRADING,
            }

            explanation = explain_signal(pred, strategies, equity)
            risk_note = evaluate_trade_risk(trade_proposal, equity)

            direction_emoji = "📈" if pred["direction"] == "UP" else "📉"
            mode_tag = "🟢 LIVE" if LIVE_TRADING else "🧪 PAPER"
            trades_left = MAX_TRADES_PER_DAY - get_todays_trade_count()

            msg = (
                f"{direction_emoji} *Trade Proposal — {ticker}* [{mode_tag}]\n\n"
                f"💵 Price      : ${pred['current_price']}\n"
                f"🎯 Direction  : *{pred['direction']}* in {PREDICTION_HORIZON_DAYS} days\n"
                f"📊 Confidence : {pred['confidence']}%\n"
                f"🎰 Strategy   : {strategies[0]['name']}\n"
            )
            if best_strike:
                msg += (
                    f"📋 Option     : ${best_strike.get('strike')} {option_type.upper()} "
                    f"exp {strikes_data.get('expiry', '')}\n"
                    f"💰 Est. Cost  : ${estimated_cost:.0f} (1 contract)\n"
                )

            msg += (
                f"\n🤖 *AI Analysis:*\n{explanation}\n\n"
                f"⚠️ *Risk:*\n{risk_note}\n\n"
                f"─────────────────────────\n"
                f"✅ `/yes_{ticker}` — approve this trade\n"
                f"❌ `/no_{ticker}` — skip this trade\n"
                f"❓ `/ask {ticker} <question>` — ask AI\n"
                f"⏰ Expires in {APPROVAL_TIMEOUT_MINUTES} min\n"
                f"📅 Trades remaining today: {trades_left}/{MAX_TRADES_PER_DAY}"
            )

            _pending_approvals[ticker] = {
                "trade": trade_proposal,
                "pred": pred,
                "strategies": strategies,
                "expires_at": datetime.now() + timedelta(minutes=APPROVAL_TIMEOUT_MINUTES),
            }

            audit("PROPOSAL_SENT", {"ticker": ticker, "action": action, "cost": estimated_cost})
            await _send(msg)
            signals_found += 1

        except Exception as e:
            logger.error(f"Error scanning {ticker}: {e}")
            audit("SCAN_ERROR", {"ticker": ticker, "error": str(e)})

    audit("SCAN_END", {"signals_found": signals_found})
    if signals_found == 0:
        logger.info("Scan complete — no qualifying signals.")


# ─── Telegram command handlers ────────────────────────────────────────────────

async def cmd_yes(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    /yes_TICKER — User explicitly approves a pending trade proposal.
    Runs ALL rules again at execution time (not just at proposal time).
    Shows a cancel window before executing.
    """
    global _agent_stopped
    if _agent_stopped:
        await update.message.reply_text("🛑 Agent is stopped. Use /start to resume.")
        return

    command = update.message.text.strip()
    ticker = command.replace("/yes_", "").upper()

    if ticker not in _pending_approvals:
        await update.message.reply_text(
            f"No pending proposal for {ticker}.\n"
            "It may have expired or already been actioned. Use /scan to generate a fresh one."
        )
        return

    entry = _pending_approvals[ticker]
    if datetime.now() > entry["expires_at"]:
        _pending_approvals.pop(ticker)
        await update.message.reply_text(f"⏰ Proposal for {ticker} has expired. Use /scan for a fresh signal.")
        return

    trade = entry["trade"]
    audit("USER_APPROVED", {"ticker": ticker, "trade": trade})

    # ── Re-run ALL rules at execution time ────────────────────────────────────
    try:
        portfolio = get_portfolio()
        pnl = get_todays_pnl()
        validate_trade(
            ticker=ticker,
            action=trade["action"],
            estimated_cost=trade["estimated_cost"],
            portfolio_equity=portfolio["equity"],
            day_return_pct=pnl["day_return_pct"],
            confidence_pct=trade["confidence"],
        )
    except RuleViolation as e:
        audit("TRADE_BLOCKED_AT_EXECUTION", {"ticker": ticker, "reason": str(e)})
        await update.message.reply_text(f"🚫 *Trade blocked by safety rule:*\n\n{e}", parse_mode="Markdown")
        _pending_approvals.pop(ticker, None)
        return
    except Exception as e:
        await update.message.reply_text(f"❌ Could not verify rules: {e}")
        return

    # ── Cancel window — echo exactly what's about to happen ──────────────────
    mode = "🟢 LIVE ORDER" if not trade["dry_run"] else "🧪 PAPER (no real money)"
    echo_msg = (
        f"⚙️ *About to execute in {CANCEL_WINDOW_SECONDS} seconds:*\n\n"
        f"Action  : {trade['action']}\n"
        f"Ticker  : {trade['ticker']}\n"
        f"Strike  : ${trade.get('strike', 'N/A')}\n"
        f"Expiry  : {trade.get('expiry', 'N/A')}\n"
        f"Cost    : ${trade['estimated_cost']:.0f}\n"
        f"Mode    : {mode}\n\n"
        f"Send /cancel_{ticker} NOW to abort."
    )
    await update.message.reply_text(echo_msg, parse_mode="Markdown")
    audit("CANCEL_WINDOW_OPEN", {"ticker": ticker, "seconds": CANCEL_WINDOW_SECONDS})

    await asyncio.sleep(CANCEL_WINDOW_SECONDS)

    # Check if user cancelled during the window
    if ticker not in _pending_approvals:
        await update.message.reply_text(f"✅ Trade for {ticker} was cancelled during the window.")
        return

    _pending_approvals.pop(ticker, None)

    # ── Execute ───────────────────────────────────────────────────────────────
    try:
        if trade.get("strike") and trade.get("expiry"):
            result = buy_option(
                ticker=trade["ticker"],
                expiry=trade["expiry"],
                strike=float(trade["strike"]),
                option_type=trade["option_type"],
                quantity=1,
                dry_run=trade["dry_run"],
            )
        else:
            result = buy_stock(
                ticker=trade["ticker"],
                amount_usd=trade["estimated_cost"],
                dry_run=trade["dry_run"],
            )

        record_trade(ticker, trade["action"], {
            "strike": trade.get("strike"),
            "expiry": trade.get("expiry"),
            "cost": trade["estimated_cost"],
            "order_id": result.get("order_id", ""),
            "live": not trade["dry_run"],
        })

        status_emoji = "✅" if result.get("status") not in ("ERROR",) else "❌"
        msg = (
            f"{status_emoji} *Order {result.get('status', 'submitted')}* [{mode}]\n\n"
            f"Ticker   : {result.get('ticker')}\n"
            f"Action   : {result.get('action')}\n"
            f"Qty      : {result.get('quantity', 1)} contract(s)\n"
            f"Order ID : `{result.get('order_id', 'N/A')}`\n\n"
            f"📅 Trades today: {get_todays_trade_count()}/{MAX_TRADES_PER_DAY}\n"
            f"_Check Robinhood app for fill confirmation._"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")
        audit("TRADE_SUBMITTED", {"ticker": ticker, "result": result})

    except Exception as e:
        audit("TRADE_FAILED", {"ticker": ticker, "error": str(e)})
        await update.message.reply_text(f"❌ Order failed: {e}")


async def cmd_no(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/no_TICKER — Reject a pending trade."""
    ticker = update.message.text.strip().replace("/no_", "").upper()
    if ticker in _pending_approvals:
        _pending_approvals.pop(ticker)
        audit("USER_REJECTED", {"ticker": ticker})
        await update.message.reply_text(f"❌ Trade for {ticker} rejected.")
    else:
        await update.message.reply_text(f"No pending proposal for {ticker}.")


async def cmd_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/cancel_TICKER — Cancel a trade during the cancel window."""
    ticker = update.message.text.strip().replace("/cancel_", "").upper()
    if ticker in _pending_approvals:
        _pending_approvals.pop(ticker)
        audit("USER_CANCELLED_WINDOW", {"ticker": ticker})
        await update.message.reply_text(f"🚫 Trade for {ticker} cancelled during cancel window.")
    else:
        await update.message.reply_text(f"Nothing to cancel for {ticker}.")


async def cmd_stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/stop — Immediately halt all scanning and trading (runtime only)."""
    global _agent_stopped
    _agent_stopped = True
    _pending_approvals.clear()
    audit("AGENT_STOPPED", {"by": "user command"})
    await update.message.reply_text(
        "🛑 *Agent stopped.*\n\n"
        "All pending proposals cleared. No scans or trades will run.\n"
        "Use /start to resume or restart the script.",
        parse_mode="Markdown",
    )


async def cmd_start_agent(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/start — Resume the agent after a /stop."""
    global _agent_stopped
    _agent_stopped = False
    audit("AGENT_RESUMED", {"by": "user command"})
    await update.message.reply_text(
        "✅ *Agent resumed.*\nScanning will resume on the next scheduled interval.\n"
        "Use /scan to trigger immediately.",
        parse_mode="Markdown",
    )


async def cmd_freeze(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/freeze — Write AGENT_FROZEN=true to .env to survive restarts."""
    audit("FREEZE_REQUESTED", {})
    # Update the .env file
    env_path = ".env"
    lines = []
    found = False
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                if line.startswith("AGENT_FROZEN="):
                    lines.append("AGENT_FROZEN=true\n")
                    found = True
                else:
                    lines.append(line)
    if not found:
        lines.append("AGENT_FROZEN=true\n")
    with open(env_path, "w") as f:
        f.writelines(lines)

    global _agent_stopped
    _agent_stopped = True
    _pending_approvals.clear()
    await update.message.reply_text(
        "❄️ *Agent FROZEN.*\n\n"
        "AGENT_FROZEN=true written to .env.\n"
        "The agent will stay frozen even after restart.\n"
        "Edit .env and set AGENT_FROZEN=false to unfreeze.",
        parse_mode="Markdown",
    )


async def cmd_rules(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/rules — Show all current safety rules and their values."""
    await update.message.reply_text(format_rules_summary(), parse_mode="Markdown")


async def cmd_ask(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/ask <question> — Ask the AI advisor anything."""
    question = update.message.text.strip()[len("/ask"):].strip()
    if not question:
        await update.message.reply_text("Usage: /ask What is a covered call?")
        return
    await update.message.reply_text("🤔 Thinking...")
    ctx = {"pending_trades": list(_pending_approvals.keys())} if _pending_approvals else {}
    answer = answer_question(question, ctx)
    await update.message.reply_text(f"🤖 {answer}")


async def cmd_portfolio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/portfolio — Show Robinhood portfolio with AI commentary."""
    await update.message.reply_text("📊 Fetching portfolio...")
    try:
        portfolio = get_portfolio()
        positions = get_positions()
        options_pos = get_options_positions()
        summary = summarize_portfolio(positions, options_pos, portfolio)
        msg = (
            f"💼 *Portfolio*\n\n"
            f"💵 Equity      : ${portfolio['equity']:,.2f}\n"
            f"💰 Buying Power: ${portfolio['buying_power']:,.2f}\n"
            f"📈 Today's P&L : ${portfolio['day_return']:+,.2f} ({portfolio['day_return_pct']:+.2f}%)\n\n"
            f"🤖 *AI Commentary:*\n{summary}"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")
    except Exception as e:
        await update.message.reply_text(f"❌ Portfolio error: {e}")


async def cmd_scan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/scan — Manually trigger a market scan right now."""
    if _agent_stopped:
        await update.message.reply_text("🛑 Agent is stopped. Use /start first.")
        return
    await update.message.reply_text("🔍 Scanning market...")
    await scan_and_signal()
    if not _pending_approvals:
        await update.message.reply_text("Scan complete — no qualifying signals right now.")


async def cmd_pending(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/pending — List all pending trade proposals."""
    if not _pending_approvals:
        await update.message.reply_text("No pending proposals.")
        return
    lines = ["⏳ *Pending Proposals:*\n"]
    for ticker, entry in _pending_approvals.items():
        mins_left = max(0, int((entry["expires_at"] - datetime.now()).total_seconds() / 60))
        t = entry["trade"]
        lines.append(
            f"• *{ticker}* — {t.get('action')} ${t.get('strike','?')} "
            f"{t.get('expiry','')} — {mins_left}m left\n"
            f"  `/yes_{ticker}` | `/no_{ticker}`"
        )
    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/status — Show agent state."""
    state = "🛑 STOPPED" if _agent_stopped else "✅ RUNNING"
    market = "🟢 OPEN" if is_market_open() else "🔴 CLOSED"
    mode = "🟢 LIVE" if LIVE_TRADING else "🧪 PAPER"
    await update.message.reply_text(
        f"🤖 *Agent Status*\n\n"
        f"State     : {state}\n"
        f"Market    : {market}\n"
        f"Mode      : {mode}\n"
        f"Scan every: {SCAN_INTERVAL_MINUTES} min\n"
        f"Pending   : {len(_pending_approvals)} proposal(s)\n"
        f"Trades today: {get_todays_trade_count()}/{MAX_TRADES_PER_DAY}\n\n"
        f"Use /rules to see all safety limits.",
        parse_mode="Markdown",
    )


async def cmd_log(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/log — Show the last 10 audit log entries."""
    from rules import AUDIT_LOG_PATH
    if not AUDIT_LOG_PATH.exists():
        await update.message.reply_text("No audit log yet.")
        return
    with open(AUDIT_LOG_PATH) as f:
        lines = f.readlines()
    last_10 = lines[-10:]
    import json
    entries = []
    for line in last_10:
        try:
            e = json.loads(line)
            entries.append(f"`{e['timestamp'][11:19]}` {e['event']}")
        except Exception:
            pass
    await update.message.reply_text(
        "📋 *Last 10 audit entries:*\n\n" + "\n".join(entries),
        parse_mode="Markdown",
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/help — All commands."""
    await update.message.reply_text(
        "🤖 *Options Trading Agent*\n\n"
        "*Approvals:*\n"
        "/yes\\_TICKER — Approve a trade proposal\n"
        "/no\\_TICKER — Reject a proposal\n"
        "/cancel\\_TICKER — Cancel during the cancel window\n\n"
        "*Control:*\n"
        "/stop — Immediately halt all scanning & trading\n"
        "/start — Resume after a stop\n"
        "/freeze — Freeze agent permanently (survives restart)\n"
        "/scan — Manually trigger a market scan\n\n"
        "*Info:*\n"
        "/status — Agent state\n"
        "/rules — All active safety rules\n"
        "/portfolio — Robinhood portfolio + AI commentary\n"
        "/pending — Pending proposals\n"
        "/log — Last 10 audit entries\n"
        "/ask <question> — Ask the AI anything\n\n"
        "*The agent NEVER trades without your /yes\\_TICKER command.*",
        parse_mode="Markdown",
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Plain text messages → AI Q&A."""
    question = update.message.text.strip()
    if question:
        answer = answer_question(question)
        await update.message.reply_text(f"🤖 {answer}")


# ─── Helpers ──────────────────────────────────────────────────────────────────

async def _send(message: str):
    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    await bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=message, parse_mode="Markdown")


# ─── Entry point ──────────────────────────────────────────────────────────────

def run_agent():
    if not TELEGRAM_BOT_TOKEN:
        raise ValueError("Set TELEGRAM_BOT_TOKEN in your .env file.")

    logger.info("Logging in to Robinhood...")
    rh_login()

    mode_str = "LIVE TRADING 🟢" if LIVE_TRADING else "PAPER MODE 🧪 (safe)"
    logger.info(f"Mode: {mode_str}")

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    # Control
    app.add_handler(CommandHandler("start", cmd_start_agent))
    app.add_handler(CommandHandler("stop", cmd_stop))
    app.add_handler(CommandHandler("freeze", cmd_freeze))
    app.add_handler(CommandHandler("scan", cmd_scan))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("rules", cmd_rules))
    app.add_handler(CommandHandler("portfolio", cmd_portfolio))
    app.add_handler(CommandHandler("pending", cmd_pending))
    app.add_handler(CommandHandler("log", cmd_log))
    app.add_handler(CommandHandler("ask", cmd_ask))

    # Approval handlers (dynamic: /yes_AAPL, /no_TSLA, /cancel_NVDA)
    app.add_handler(MessageHandler(filters.Regex(r"^/yes_[A-Z^.]+$"), cmd_yes))
    app.add_handler(MessageHandler(filters.Regex(r"^/no_[A-Z^.]+$"), cmd_no))
    app.add_handler(MessageHandler(filters.Regex(r"^/cancel_[A-Z^.]+$"), cmd_cancel))

    # Free-text Q&A
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    scheduler = AsyncIOScheduler()
    scheduler.add_job(
        scan_and_signal,
        "interval",
        minutes=SCAN_INTERVAL_MINUTES,
        id="market_scan",
        next_run_time=datetime.now(),
    )

    async def post_init(application):
        scheduler.start()
        await _send(
            f"🤖 *Options Trading Agent started!*\n\n"
            f"Mode: {mode_str}\n\n"
            f"The agent will NEVER trade without your explicit approval.\n"
            f"Use /rules to review all safety limits.\n"
            f"Use /help to see all commands."
        )

    app.post_init = post_init
    logger.info("Starting Telegram bot...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    run_agent()
