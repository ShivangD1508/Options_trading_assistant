"""
dashboard.py
Streamlit web dashboard for the Options Trading Assistant.

Run with:  streamlit run dashboard.py
"""
import json
import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from backtester import backtest_simple_signal, format_backtest_summary
from config import (
    APPROVAL_TIMEOUT_MINUTES,
    DEFAULT_WATCHLIST,
    PREDICTION_HORIZON_DAYS,
    SCAN_INTERVAL_MINUTES,
)
from llm_advisor import answer_question, evaluate_trade_risk, explain_signal, summarize_portfolio
from market_data import get_multiple_quotes, get_options_chain, get_price_history, get_quote
from options_advisor import (
    black_scholes_price,
    compute_greeks,
    find_good_strikes,
    recommend_strategy,
)
from prediction import predict_next, train_model
from rules import (
    MIN_CONFIDENCE_PCT,
    RuleViolation,
    audit,
    format_rules_summary,
    get_todays_trade_count,
    record_trade,
    validate_trade,
    AGENT_FROZEN,
    MAX_TRADES_PER_DAY,
    CANCEL_WINDOW_SECONDS,
)

LIVE_TRADING = os.getenv("LIVE_TRADING", "false").lower() == "true"

logging.basicConfig(level=logging.WARNING)

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Options Trading Assistant",
    page_icon="📈",
    layout="wide",
)

# ─── Session state init ───────────────────────────────────────────────────────
if "pending_proposals" not in st.session_state:
    st.session_state.pending_proposals = {}   # { ticker: proposal_dict }
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "cancel_flags" not in st.session_state:
    st.session_state.cancel_flags = set()
if "scan_running" not in st.session_state:
    st.session_state.scan_running = False
if "last_scan_time" not in st.session_state:
    st.session_state.last_scan_time = None


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _try_robinhood():
    """Try to import and login to Robinhood. Returns (portfolio, positions, options_pos) or None."""
    try:
        from robinhood import (
            get_portfolio, get_positions, get_options_positions,
            get_open_orders, get_todays_pnl, is_market_open,
            buy_option, buy_stock, login,
        )
        login()
        return get_portfolio, get_positions, get_options_positions, get_open_orders, get_todays_pnl, is_market_open, buy_option, buy_stock
    except Exception as e:
        return None


def _run_dashboard_scan():
    """
    Synchronous scan for the dashboard (no Telegram).
    Returns list of proposal dicts.
    """
    proposals = []

    # Try to get portfolio equity for risk checks
    rh = _try_robinhood()
    equity = 10_000.0  # fallback
    day_return_pct = 0.0
    if rh:
        get_portfolio, *_ = rh
        try:
            port = get_portfolio()
            equity = port.get("equity", 10_000.0)
            day_return_pct = port.get("day_return_pct", 0.0)
        except Exception:
            pass

    for ticker in DEFAULT_WATCHLIST:
        try:
            trained = train_model(ticker, horizon=PREDICTION_HORIZON_DAYS)
            pred = predict_next(ticker, trained_result=trained)

            if pred["confidence"] < MIN_CONFIDENCE_PCT:
                continue

            strategies = recommend_strategy(pred, iv_percentile=50)
            if not strategies:
                continue

            strikes_data = find_good_strikes(ticker, pred["direction"])
            best_strike = None
            estimated_cost = 300.0  # fallback
            if "suggested_strikes" in strikes_data and strikes_data["suggested_strikes"]:
                best = strikes_data["suggested_strikes"][0]
                best_strike = best
                estimated_cost = round(best.get("lastPrice", best.get("ask", 0)) * 100, 2)
                if estimated_cost <= 0:
                    estimated_cost = 300.0

            option_type = "call" if pred["direction"] == "UP" else "put"
            action = f"BUY {option_type.upper()}"

            # Rules check
            try:
                validate_trade(
                    ticker=ticker,
                    action=action,
                    estimated_cost=estimated_cost,
                    portfolio_equity=equity,
                    day_return_pct=day_return_pct,
                    confidence_pct=pred["confidence"],
                )
            except RuleViolation as e:
                proposals.append({
                    "ticker": ticker,
                    "blocked": True,
                    "block_reason": str(e),
                    "direction": pred["direction"],
                    "confidence": pred["confidence"],
                    "current_price": pred["current_price"],
                })
                continue

            try:
                explanation = explain_signal(pred, strategies, equity)
                risk_note = evaluate_trade_risk({
                    "action": action, "ticker": ticker,
                    "option_type": option_type,
                    "strike": best_strike.get("strike") if best_strike else None,
                    "expiry": strikes_data.get("expiry", ""),
                    "estimated_cost": estimated_cost,
                }, equity)
            except Exception:
                explanation = pred.get("explanation", "N/A")
                risk_note = "Could not generate AI risk note (check OPENAI_API_KEY)."

            proposals.append({
                "ticker": ticker,
                "blocked": False,
                "direction": pred["direction"],
                "option_type": option_type,
                "action": action,
                "strategy": strategies[0]["name"],
                "expiry": strikes_data.get("expiry", ""),
                "strike": best_strike.get("strike") if best_strike else None,
                "estimated_cost": estimated_cost,
                "confidence": pred["confidence"],
                "current_price": pred["current_price"],
                "explanation": explanation,
                "risk_note": risk_note,
                "dry_run": not LIVE_TRADING,
                "expires_at": (datetime.now() + timedelta(minutes=APPROVAL_TIMEOUT_MINUTES)).isoformat(),
            })
            audit("DASHBOARD_PROPOSAL", {"ticker": ticker, "action": action})

        except Exception as e:
            proposals.append({
                "ticker": ticker,
                "blocked": True,
                "block_reason": f"Scan error: {e}",
                "direction": "?",
                "confidence": 0,
                "current_price": 0,
            })

    return proposals


# ─── Header ──────────────────────────────────────────────────────────────────
mode_tag = "🟢 LIVE TRADING" if LIVE_TRADING else "🧪 PAPER MODE"
frozen_tag = " | ❄️ AGENT FROZEN" if AGENT_FROZEN else ""
st.title(f"📈 Options Trading Assistant  {mode_tag}{frozen_tag}")
st.caption("Your personal AI-powered options trading companion")

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    ticker = st.text_input("Stock Ticker", value="AAPL").upper().strip()

    st.markdown("**Quick Select:**")
    cols = st.columns(3)
    for i, sym in enumerate(DEFAULT_WATCHLIST):
        if cols[i % 3].button(sym, key=f"qs_{sym}"):
            ticker = sym

    st.markdown("---")
    st.markdown("**Agent Status**")

    try:
        from robinhood import is_market_open
        market_status = "🟢 OPEN" if is_market_open() else "🔴 CLOSED"
    except Exception:
        market_status = "⚪ Unknown (configure .env)"

    st.markdown(f"Market: **{market_status}**")
    st.markdown(f"Mode: **{mode_tag}**")
    st.markdown(f"Trades today: **{get_todays_trade_count()}/{MAX_TRADES_PER_DAY}**")
    if AGENT_FROZEN:
        st.error("❄️ Agent is FROZEN\nSet AGENT_FROZEN=false in .env")

    if st.session_state.last_scan_time:
        st.caption(f"Last scan: {st.session_state.last_scan_time.strftime('%H:%M:%S')}")

    pending_count = len([p for p in st.session_state.pending_proposals.values() if not p.get("blocked")])
    if pending_count:
        st.warning(f"⏳ {pending_count} pending approval(s)")

    st.markdown("---")
    auto_refresh = st.checkbox("Auto-refresh portfolio (60s)", value=False)


# ─── Auto-refresh (portfolio only) ────────────────────────────────────────────
if auto_refresh:
    st_autorefresh(interval=60_000, key="portfolio_refresh")


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_portfolio, tab_agent, tab_market, tab_predict, tab_advisor, tab_backtest, tab_chat, tab_audit, tab_learn = st.tabs([
    "💼 Portfolio",
    "🤖 Live Agent",
    "📊 Market Overview",
    "🧠 AI Prediction",
    "🎯 Options Advisor",
    "📉 Backtester",
    "💬 AI Chat",
    "📋 Audit Log",
    "📚 Learn Options",
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Portfolio
# ════════════════════════════════════════════════════════════════════════════
with tab_portfolio:
    st.subheader("💼 Robinhood Portfolio")

    rh = _try_robinhood()

    if rh is None:
        st.warning(
            "Robinhood not connected. Add `ROBINHOOD_USERNAME` and `ROBINHOOD_PASSWORD` to your `.env` file.\n\n"
            "First login will prompt for MFA in the terminal."
        )
    else:
        get_portfolio, get_positions, get_options_positions, get_open_orders, get_todays_pnl, is_market_open, *_ = rh

        col_refresh, col_ai = st.columns([1, 4])
        do_refresh = col_refresh.button("🔄 Refresh", key="port_refresh")

        with st.spinner("Loading portfolio..."):
            try:
                portfolio = get_portfolio()
                positions = get_positions()
                options_pos = get_options_positions()
                pnl = get_todays_pnl()

                # ── Top metrics ───────────────────────────────────────────
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Total Equity", f"${portfolio['equity']:,.2f}")
                m2.metric("Buying Power", f"${portfolio['buying_power']:,.2f}")
                m3.metric("Cash", f"${portfolio['cash']:,.2f}")
                pnl_color = "normal" if pnl["day_return"] >= 0 else "inverse"
                m4.metric(
                    "Today's P&L",
                    f"${pnl['day_return']:+,.2f}",
                    delta=f"{pnl['day_return_pct']:+.2f}%",
                )
                m5.metric("Withdrawable", f"${portfolio['withdrawable_amount']:,.2f}")

                st.markdown("---")

                # ── Stock positions ───────────────────────────────────────
                st.subheader("📦 Stock Positions")
                if positions.empty:
                    st.info("No open stock positions.")
                else:
                    def _color_pnl(val):
                        color = "green" if val > 0 else ("red" if val < 0 else "gray")
                        return f"color: {color}"

                    styled = positions.style.applymap(_color_pnl, subset=["unrealized_pnl", "pnl_pct"])
                    st.dataframe(styled, use_container_width=True)

                # ── Options positions ─────────────────────────────────────
                st.subheader("🎯 Options Positions")
                if options_pos.empty:
                    st.info("No open options positions.")
                else:
                    st.dataframe(options_pos, use_container_width=True)

                # ── Open orders ───────────────────────────────────────────
                st.subheader("⏳ Open Orders")
                try:
                    orders = get_open_orders()
                    stock_orders = orders.get("stock_orders", [])
                    opt_orders = orders.get("option_orders", [])
                    if not stock_orders and not opt_orders:
                        st.info("No pending orders.")
                    else:
                        if stock_orders:
                            st.markdown("**Stock orders:**")
                            st.json(stock_orders)
                        if opt_orders:
                            st.markdown("**Option orders:**")
                            st.json(opt_orders)
                except Exception as e:
                    st.warning(f"Could not fetch open orders: {e}")

                # ── AI portfolio summary ───────────────────────────────────
                st.markdown("---")
                if st.button("🤖 Get AI Portfolio Summary", key="ai_port_btn"):
                    with st.spinner("Asking GPT-4o to review your portfolio..."):
                        try:
                            summary = summarize_portfolio(positions, options_pos, portfolio)
                            st.info(f"🤖 **AI Summary:**\n\n{summary}")
                        except Exception as e:
                            st.error(f"AI summary error: {e}\n\nCheck OPENAI_API_KEY in .env")

            except Exception as e:
                st.error(f"Portfolio error: {e}")
                st.info("Make sure your Robinhood credentials are set in `.env` and you've completed MFA in the terminal.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Live Agent
# ════════════════════════════════════════════════════════════════════════════
with tab_agent:
    st.subheader("🤖 Live Trading Agent")

    if AGENT_FROZEN:
        st.error("❄️ Agent is FROZEN. Set `AGENT_FROZEN=false` in your `.env` file to resume.")

    # ── Rules summary ─────────────────────────────────────────────────────
    with st.expander("🔒 Active Safety Rules", expanded=False):
        st.code(format_rules_summary())

    st.markdown("---")

    # ── Scan controls ─────────────────────────────────────────────────────
    st.markdown("### 🔍 Market Scan")
    st.caption(f"Scans your watchlist: {', '.join(DEFAULT_WATCHLIST)}")

    col_scan, col_clear = st.columns([1, 4])
    scan_clicked = col_scan.button("▶ Scan Now", type="primary", disabled=AGENT_FROZEN)
    if col_clear.button("🗑 Clear All Proposals"):
        st.session_state.pending_proposals = {}
        st.rerun()

    if scan_clicked:
        with st.spinner(f"Scanning {len(DEFAULT_WATCHLIST)} tickers... (this takes ~30–60s)"):
            proposals = _run_dashboard_scan()
            st.session_state.pending_proposals = {p["ticker"]: p for p in proposals}
            st.session_state.last_scan_time = datetime.now()
        if proposals:
            st.success(f"Scan complete — {len([p for p in proposals if not p.get('blocked')])} signal(s) found.")
        else:
            st.info("Scan complete — no qualifying signals right now.")
        st.rerun()

    st.markdown("---")

    # ── Pending proposals ─────────────────────────────────────────────────
    st.markdown("### ⏳ Pending Proposals")

    if not st.session_state.pending_proposals:
        st.info("No proposals yet. Click **Scan Now** to check for signals.")
    else:
        for ticker_key, proposal in list(st.session_state.pending_proposals.items()):

            # Expired?
            expires_at = datetime.fromisoformat(proposal.get("expires_at", datetime.now().isoformat()))
            expired = datetime.now() > expires_at

            direction_emoji = "📈" if proposal["direction"] == "UP" else "📉"
            blocked = proposal.get("blocked", False)

            if blocked:
                with st.expander(f"🚫 {ticker_key} — Blocked by safety rule", expanded=False):
                    st.error(proposal.get("block_reason", "Unknown rule violation"))
                    st.caption(f"Confidence: {proposal['confidence']}% | Direction: {proposal['direction']}")
                    if st.button(f"Dismiss {ticker_key}", key=f"dismiss_{ticker_key}"):
                        del st.session_state.pending_proposals[ticker_key]
                        st.rerun()
                continue

            label = (
                f"{direction_emoji} {ticker_key} — {proposal['action']} "
                f"${proposal.get('strike', '?')} {proposal.get('option_type','').upper()} "
                f"exp {proposal.get('expiry', '?')} | "
                f"Confidence: {proposal['confidence']}% | "
                f"Est. cost: ${proposal['estimated_cost']:.0f}"
            )
            if expired:
                label = f"⏰ EXPIRED — {label}"

            with st.expander(label, expanded=not expired):
                if expired:
                    st.warning("This proposal has expired. Run a new scan for a fresh signal.")
                    if st.button(f"Dismiss {ticker_key}", key=f"exp_dismiss_{ticker_key}"):
                        del st.session_state.pending_proposals[ticker_key]
                        st.rerun()
                    continue

                c1, c2, c3 = st.columns(3)
                c1.metric("Ticker", ticker_key)
                c2.metric("Current Price", f"${proposal['current_price']}")
                c3.metric("Confidence", f"{proposal['confidence']}%")

                c4, c5, c6 = st.columns(3)
                c4.metric("Direction", proposal["direction"])
                c5.metric("Strategy", proposal["strategy"])
                c6.metric("Est. Cost", f"${proposal['estimated_cost']:.0f}")

                mode_label = "🟢 LIVE ORDER" if not proposal["dry_run"] else "🧪 PAPER (no real money)"
                st.caption(f"Mode: {mode_label}")

                st.markdown("**🤖 AI Analysis:**")
                st.info(proposal.get("explanation", "N/A"))

                st.markdown("**⚠️ Risk Assessment:**")
                st.warning(proposal.get("risk_note", "N/A"))

                mins_left = max(0, int((expires_at - datetime.now()).total_seconds() / 60))
                st.caption(f"⏰ Expires in {mins_left} min")

                st.markdown("---")
                approve_col, reject_col = st.columns(2)

                if approve_col.button(f"✅ APPROVE {ticker_key}", type="primary", key=f"approve_{ticker_key}"):
                    # Re-run all rules at execution time
                    rh_exec = _try_robinhood()
                    equity_now = 10_000.0
                    day_pct_now = 0.0
                    if rh_exec:
                        get_portfolio_fn = rh_exec[0]
                        get_todays_pnl_fn = rh_exec[4]
                        try:
                            p = get_portfolio_fn()
                            equity_now = p.get("equity", 10_000.0)
                            day_pct_now = p.get("day_return_pct", 0.0)
                        except Exception:
                            pass

                    try:
                        validate_trade(
                            ticker=ticker_key,
                            action=proposal["action"],
                            estimated_cost=proposal["estimated_cost"],
                            portfolio_equity=equity_now,
                            day_return_pct=day_pct_now,
                            confidence_pct=proposal["confidence"],
                        )
                    except RuleViolation as e:
                        st.error(f"🚫 **Trade blocked by safety rule:**\n\n{e}")
                        audit("DASHBOARD_TRADE_BLOCKED", {"ticker": ticker_key, "reason": str(e)})
                        del st.session_state.pending_proposals[ticker_key]
                        st.rerun()
                        st.stop()

                    # Cancel window countdown
                    cancel_placeholder = st.empty()
                    cancelled = False
                    for i in range(CANCEL_WINDOW_SECONDS, 0, -1):
                        if ticker_key in st.session_state.cancel_flags:
                            cancelled = True
                            break
                        cancel_placeholder.warning(
                            f"⏳ **Executing in {i} seconds...**\n\n"
                            f"Action: {proposal['action']} | Ticker: {ticker_key} | "
                            f"Strike: ${proposal.get('strike','?')} | Expiry: {proposal.get('expiry','?')} | "
                            f"Cost: ${proposal['estimated_cost']:.0f} | Mode: {mode_label}\n\n"
                            f"Click **Cancel** below to abort."
                        )
                        time.sleep(1)

                    cancel_placeholder.empty()

                    if cancelled:
                        st.session_state.cancel_flags.discard(ticker_key)
                        st.info(f"🚫 Trade for {ticker_key} cancelled.")
                        del st.session_state.pending_proposals[ticker_key]
                        audit("DASHBOARD_TRADE_CANCELLED_WINDOW", {"ticker": ticker_key})
                        st.rerun()
                    else:
                        # Execute
                        if rh_exec:
                            buy_option_fn = rh_exec[6]
                            buy_stock_fn = rh_exec[7]
                            try:
                                if proposal.get("strike") and proposal.get("expiry"):
                                    result = buy_option_fn(
                                        ticker=ticker_key,
                                        expiry=proposal["expiry"],
                                        strike=float(proposal["strike"]),
                                        option_type=proposal["option_type"],
                                        quantity=1,
                                        dry_run=proposal["dry_run"],
                                    )
                                else:
                                    result = buy_stock_fn(
                                        ticker=ticker_key,
                                        amount_usd=proposal["estimated_cost"],
                                        dry_run=proposal["dry_run"],
                                    )
                                record_trade(ticker_key, proposal["action"], {
                                    "strike": proposal.get("strike"),
                                    "expiry": proposal.get("expiry"),
                                    "cost": proposal["estimated_cost"],
                                    "order_id": result.get("order_id", ""),
                                    "live": not proposal["dry_run"],
                                })
                                st.success(
                                    f"✅ **Order submitted!**\n\n"
                                    f"Status: {result.get('status', 'unknown')} | "
                                    f"Order ID: {result.get('order_id', 'N/A')}\n\n"
                                    f"Check the Robinhood app for fill confirmation."
                                )
                                audit("DASHBOARD_TRADE_EXECUTED", {"ticker": ticker_key, "result": result})
                            except Exception as e:
                                st.error(f"❌ Order failed: {e}")
                                audit("DASHBOARD_TRADE_FAILED", {"ticker": ticker_key, "error": str(e)})
                        else:
                            st.warning("Robinhood not connected — cannot execute. Configure .env first.")

                        del st.session_state.pending_proposals[ticker_key]
                        st.rerun()

                if reject_col.button(f"❌ REJECT {ticker_key}", key=f"reject_{ticker_key}"):
                    audit("DASHBOARD_TRADE_REJECTED", {"ticker": ticker_key})
                    del st.session_state.pending_proposals[ticker_key]
                    st.rerun()

                # Cancel button during window (shown at all times so user can click during countdown)
                if st.button(f"⛔ Cancel execution of {ticker_key}", key=f"cancel_window_{ticker_key}"):
                    st.session_state.cancel_flags.add(ticker_key)
                    st.rerun()


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Market Overview
# ════════════════════════════════════════════════════════════════════════════
with tab_market:
    st.subheader(f"Market Data — {ticker}")

    col1, col2 = st.columns([1, 2])

    with col1:
        with st.spinner("Fetching quote..."):
            try:
                q = get_quote(ticker)
                st.metric("Current Price", f"${q['price']:.2f}")
                st.metric("Day High / Low", f"${q['high']:.2f} / ${q['low']:.2f}")
                st.metric("52W High / Low", f"${q['52w_high']:.2f} / ${q['52w_low']:.2f}")
                st.metric("Volume", f"{q['volume']:,}")
                if q["pe_ratio"]:
                    st.metric("P/E Ratio", f"{q['pe_ratio']:.1f}")
                if q["beta"]:
                    st.metric("Beta", f"{q['beta']:.2f}")
                st.info(f"**{q['name']}**\nSector: {q['sector']}")
            except Exception as e:
                st.error(f"Could not fetch quote: {e}")

    with col2:
        period = st.selectbox("Chart Period", ["1mo", "3mo", "6mo", "1y", "2y"], index=3)
        with st.spinner("Loading chart..."):
            try:
                df = get_price_history(ticker, period=period)
                fig = go.Figure()
                fig.add_trace(go.Candlestick(
                    x=df.index, open=df["Open"], high=df["High"],
                    low=df["Low"], close=df["Close"], name=ticker,
                ))
                fig.update_layout(
                    title=f"{ticker} Price Chart",
                    xaxis_rangeslider_visible=False,
                    height=400,
                )
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Chart error: {e}")

    st.markdown("---")
    st.subheader("Watchlist")
    with st.spinner("Loading watchlist..."):
        try:
            wl = get_multiple_quotes(DEFAULT_WATCHLIST)
            if not wl.empty:
                st.dataframe(
                    wl[["ticker", "name", "price", "high", "low", "volume", "pe_ratio", "beta"]],
                    use_container_width=True,
                )
        except Exception as e:
            st.warning(f"Watchlist error: {e}")


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — AI Prediction
# ════════════════════════════════════════════════════════════════════════════
with tab_predict:
    st.subheader(f"AI Price Direction Prediction — {ticker}")
    st.info(
        "The model uses **technical indicators** (RSI, MACD, Bollinger Bands, etc.) "
        "and a **Gradient Boosting** machine learning classifier trained on historical data."
    )

    horizon = st.slider("Prediction horizon (days)", min_value=1, max_value=30, value=5)

    if st.button("🚀 Run Prediction", type="primary"):
        with st.spinner(f"Training model on {ticker} history..."):
            try:
                trained = train_model(ticker, horizon=horizon)
                pred = predict_next(ticker, trained_result=trained)

                col1, col2, col3 = st.columns(3)
                col1.metric("Direction", pred["direction"], delta=pred["direction"])
                col2.metric("Confidence", f"{pred['confidence']}%")
                col3.metric("Model Accuracy", f"{pred['model_accuracy']}%")

                if pred["direction"] == "UP":
                    st.success(f"📈 {pred['signal']}")
                else:
                    st.error(f"📉 {pred['signal']}")

                st.markdown("**Key Indicator Signals:**")
                for part in pred["explanation"].split(" | "):
                    st.write(f"- {part}")

                st.markdown("**Top 10 Most Important Features:**")
                fi = trained["feature_importances"].head(10).reset_index()
                fi.columns = ["Feature", "Importance"]
                fig = px.bar(fi, x="Importance", y="Feature", orientation="h")
                st.plotly_chart(fig, use_container_width=True)

                st.session_state["last_prediction"] = pred

            except Exception as e:
                st.error(f"Prediction error: {e}")


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — Options Advisor
# ════════════════════════════════════════════════════════════════════════════
with tab_advisor:
    st.subheader(f"Options Strategy Advisor — {ticker}")

    col1, col2 = st.columns(2)
    with col1:
        direction = st.radio("Your outlook on the stock:", ["UP (Bullish)", "DOWN (Bearish)"])
    with col2:
        iv_pct = st.slider("Where is IV right now? (0=very low, 100=very high)", 0, 100, 50)

    direction_key = "UP" if "UP" in direction else "DOWN"

    if st.button("Get Strategy Recommendations", type="primary"):
        pred_mock = {"direction": direction_key, "confidence": 70, "signal": "signal"}
        strategies = recommend_strategy(pred_mock, iv_pct)

        for i, s in enumerate(strategies):
            with st.expander(f"🎯 {s['name']} — {s['outlook']}", expanded=(i == 0)):
                st.write(f"**Description:** {s['description']}")
                st.write(f"**Best for:** {s['best_for']}")
                st.write(f"**Risk:** {s['risk']}")
                st.write(f"**Reward:** {s['reward']}")
                st.success(f"**Why now:** {s['reasoning']}")

    st.markdown("---")
    st.subheader("Live Options Chain")

    expiry_input = st.text_input("Expiry date (YYYY-MM-DD, leave blank for nearest)", value="")
    expiry_val = expiry_input.strip() if expiry_input.strip() else None

    if st.button("Find Good Strikes"):
        with st.spinner("Fetching options chain..."):
            try:
                result = find_good_strikes(ticker, direction_key, expiry=expiry_val)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.write(f"**{result['type']} options — expiry {result['expiry']}**")
                    st.write(f"Spot price: **${result['spot_price']:.2f}**")
                    st.info(result["tip"])
                    strikes_df = pd.DataFrame(result["suggested_strikes"])
                    strikes_df["impliedVolatility"] = (
                        (strikes_df["impliedVolatility"] * 100).round(1).astype(str) + "%"
                    )
                    st.dataframe(strikes_df, use_container_width=True)
            except Exception as e:
                st.error(f"Options error: {e}")

    st.markdown("---")
    st.subheader("Black-Scholes Option Pricer + Greeks")
    st.caption("Enter parameters to calculate the theoretical option price and Greeks.")

    c1, c2, c3, c4, c5 = st.columns(5)
    bs_spot = c1.number_input("Stock Price (S)", value=150.0)
    bs_strike = c2.number_input("Strike Price (K)", value=155.0)
    bs_days = c3.number_input("Days to Expiry", value=30, min_value=1)
    bs_iv = c4.number_input("Implied Vol (%)", value=25.0) / 100
    bs_type = c5.selectbox("Type", ["call", "put"])

    T = bs_days / 365
    price_bs = black_scholes_price(bs_spot, bs_strike, T, 0.05, bs_iv, bs_type)
    greeks = compute_greeks(bs_spot, bs_strike, T, 0.05, bs_iv, bs_type)

    g1, g2, g3, g4, g5 = st.columns(5)
    g1.metric("Theoretical Price", f"${price_bs:.2f}")
    g2.metric("Delta", greeks["delta"], help="Option price change per $1 stock move")
    g3.metric("Gamma", greeks["gamma"], help="Rate of Delta change")
    g4.metric("Theta (daily)", greeks["theta"], help="Time decay per day")
    g5.metric("Vega (per 1% IV)", greeks["vega"], help="Sensitivity to volatility change")


# ════════════════════════════════════════════════════════════════════════════
# TAB 6 — Backtester
# ════════════════════════════════════════════════════════════════════════════
with tab_backtest:
    st.subheader("Strategy Backtester")
    st.info(
        "Test how a simple signal-based strategy would have performed historically. "
        "This trades the stock itself — not options — to give you a feel for the signals."
    )

    col1, col2, col3 = st.columns(3)
    bt_ticker = col1.text_input("Ticker", value=ticker)
    bt_start = col2.date_input("Start date", value=pd.Timestamp("2022-01-01"))
    bt_end = col3.date_input("End date", value=pd.Timestamp("2024-01-01"))

    bt_strategy = st.selectbox("Strategy", ["rsi_momentum", "macd_crossover", "sma_crossover"])
    bt_capital = st.number_input("Starting Capital ($)", value=10000, step=1000)

    STRATEGY_DESCRIPTIONS = {
        "rsi_momentum": "Buy when RSI < 35 (oversold), sell when RSI > 65 (overbought).",
        "macd_crossover": "Buy when MACD line crosses above the signal line (bullish momentum).",
        "sma_crossover": "Buy when 20-day moving average crosses above 50-day moving average (golden cross).",
    }
    st.caption(f"**Strategy explained:** {STRATEGY_DESCRIPTIONS[bt_strategy]}")

    if st.button("Run Backtest", type="primary"):
        with st.spinner("Running backtest..."):
            try:
                result = backtest_simple_signal(
                    bt_ticker,
                    start=str(bt_start),
                    end=str(bt_end),
                    capital=bt_capital,
                    strategy=bt_strategy,
                )

                if "error" in result:
                    st.error(result["error"])
                else:
                    st.code(format_backtest_summary(result))

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Total Return", f"{result['total_return_pct']:+.2f}%")
                    m2.metric("Win Rate", f"{result['win_rate_pct']}%")
                    m3.metric("# Trades", result["num_trades"])
                    m4.metric("Max Drawdown", f"-{result['max_drawdown_pct']}%")

                    eq_df = pd.DataFrame({
                        "Value": result["equity_curve"][:len(result["dates"])],
                    }, index=result["dates"][:len(result["equity_curve"])])
                    fig = px.line(eq_df, y="Value", title="Portfolio Equity Curve")
                    fig.add_hline(y=bt_capital, line_dash="dot", line_color="gray", annotation_text="Start")
                    st.plotly_chart(fig, use_container_width=True)

                    if not result["trades"].empty:
                        st.subheader("Trade History")
                        st.dataframe(result["trades"], use_container_width=True)

            except Exception as e:
                st.error(f"Backtest error: {e}")


# ════════════════════════════════════════════════════════════════════════════
# TAB 7 — AI Chat
# ════════════════════════════════════════════════════════════════════════════
with tab_chat:
    st.subheader("💬 AI Trading Assistant")
    st.caption("Ask anything about options, trading strategies, signals, or your portfolio. Powered by GPT-4o.")

    # Chat history display
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                st.chat_message("user").write(content)
            else:
                st.chat_message("assistant").write(content)

    # Input
    user_input = st.chat_input("Ask me anything about options trading...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.chat_message("user").write(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Build context from session
                    ctx = {}
                    if st.session_state.pending_proposals:
                        ctx["pending_tickers"] = list(st.session_state.pending_proposals.keys())
                    if "last_prediction" in st.session_state:
                        p = st.session_state["last_prediction"]
                        ctx["last_prediction"] = f"{p.get('ticker')} {p.get('direction')} {p.get('confidence')}%"

                    answer = answer_question(user_input, ctx)
                    st.write(answer)
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                except Exception as e:
                    err = f"AI error: {e}\n\nCheck `OPENAI_API_KEY` in your `.env` file."
                    st.error(err)
                    st.session_state.chat_history.append({"role": "assistant", "content": err})

    if st.session_state.chat_history:
        if st.button("🗑 Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

    if not st.session_state.chat_history:
        st.markdown("""
**Try asking:**
- *What is a covered call and when should I use it?*
- *Explain what delta means in simple terms*
- *Is buying a call option risky for a beginner?*
- *What does IV crush mean?*
- *How do I know if an option is cheap or expensive?*
        """)


# ════════════════════════════════════════════════════════════════════════════
# TAB 8 — Audit Log
# ════════════════════════════════════════════════════════════════════════════
with tab_audit:
    st.subheader("📋 Audit Log")
    st.caption("Every scan, signal, approval, rejection, and trade execution is recorded here.")

    audit_path = Path("logs/audit.log")
    trade_path = Path("logs/trade_history.json")

    col_r1, col_r2 = st.columns([1, 4])
    if col_r1.button("🔄 Refresh Log"):
        st.rerun()

    # ── Audit events ─────────────────────────────────────────────────────
    st.markdown("### Recent Events")
    if not audit_path.exists():
        st.info("No audit log yet. Run a scan to start logging.")
    else:
        with open(audit_path) as f:
            lines = f.readlines()

        n_show = st.slider("Show last N entries", min_value=10, max_value=200, value=50, step=10)
        entries = []
        for line in lines[-n_show:]:
            try:
                e = json.loads(line)
                entries.append({
                    "Time": e["timestamp"][11:19],
                    "Event": e["event"],
                    "Details": json.dumps(e.get("details", {})),
                })
            except Exception:
                pass

        if entries:
            log_df = pd.DataFrame(entries[::-1])  # newest first
            st.dataframe(log_df, use_container_width=True)
        else:
            st.info("No log entries found.")

    # ── Trade history ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Trade History")
    if not trade_path.exists():
        st.info("No trades recorded yet.")
    else:
        with open(trade_path) as f:
            trades = json.load(f)
        if trades:
            trades_df = pd.DataFrame(trades)
            st.dataframe(trades_df, use_container_width=True)

            t1, t2, t3 = st.columns(3)
            t1.metric("Total Trades", len(trades))
            today_trades = [t for t in trades if t.get("date") == datetime.now().date().isoformat()]
            t2.metric("Today's Trades", len(today_trades))
            live_trades = [t for t in trades if t.get("live")]
            t3.metric("Live Executions", len(live_trades))
        else:
            st.info("Trade history is empty.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 9 — Learn Options
# ════════════════════════════════════════════════════════════════════════════
with tab_learn:
    st.subheader("📚 Options Trading — Beginner's Guide")

    with st.expander("What is an option?", expanded=True):
        st.markdown("""
An **option** is a contract that gives you the *right* (but not the obligation) to buy or sell
100 shares of a stock at a specific price (the **strike**) before a specific date (the **expiry**).

You pay a price for this right — called the **premium**.

There are two types:
- **Call option** — right to *BUY* 100 shares at the strike price
- **Put option** — right to *SELL* 100 shares at the strike price
        """)

    with st.expander("Calls vs Puts — When to use each"):
        st.markdown("""
| Situation | Strategy |
|---|---|
| You think stock will go UP | Buy a **Call** |
| You think stock will go DOWN | Buy a **Put** |
| You own stock and want income | Sell a **Covered Call** |
| You want to buy stock cheaper | Sell a **Cash-Secured Put** |

**Example (Long Call):**
- AAPL is at $150
- You buy a $155 Call expiring in 30 days for $3 premium
- Cost per contract = $300 (3 × 100 shares)
- Break-even at expiry = $155 + $3 = **$158**
- If AAPL goes to $170: profit = ($170 - $158) × 100 = **$1,200**
- If AAPL stays below $155: you lose **$300** (the premium)
        """)

    with st.expander("Understanding Greeks"):
        st.markdown("""
**Delta (Δ)** — How much the option price moves per $1 move in the stock.
- Call delta: 0 to 1. A delta of 0.5 means option gains $0.50 when stock rises $1.
- Put delta: -1 to 0.

**Theta (Θ)** — Time decay. Options lose value every day as expiry approaches.
- A theta of -0.05 means the option loses $5 per day (per contract).
- This works *against* option buyers and *for* option sellers.

**Vega (V)** — Sensitivity to volatility.
- High IV (implied volatility) → expensive options. Good time to sell.
- Low IV → cheap options. Good time to buy.

**Gamma (Γ)** — Rate of change of Delta. High near expiry.
        """)

    with st.expander("Risk Management Rules for Beginners"):
        st.markdown("""
1. **Never risk more than 1-2% of your account on a single trade.**
   - If you have $10,000, risk at most $100-$200 per trade.

2. **Start with paper trading** (simulated, no real money) before going live.
   - Keep `LIVE_TRADING=false` in your `.env` until you're confident.

3. **Understand your max loss before entering.** For long options, max loss = premium paid.

4. **Avoid buying options with less than 21 days to expiry** (time decay accelerates).

5. **Don't trade earnings announcements until you understand IV crush.**
   - IV spikes before earnings, then collapses after. Option buyers often lose even if correct.

6. **Keep a trading journal.** Use the Audit Log tab to review every decision.
        """)

    with st.expander("Key Terms Glossary"):
        st.markdown("""
| Term | Meaning |
|---|---|
| ITM (In the Money) | Option has intrinsic value. Call: stock > strike. Put: stock < strike. |
| OTM (Out of the Money) | No intrinsic value yet. |
| ATM (At the Money) | Strike ≈ current stock price. |
| Premium | Price you pay/receive for the option contract. |
| Expiry | The date the option contract expires worthless if not exercised. |
| Strike | The price at which you can buy (call) or sell (put) the stock. |
| Open Interest | Number of outstanding contracts. Higher = more liquid. |
| IV (Implied Volatility) | Market's expectation of future price swings. Higher IV = more expensive options. |
| IV Crush | Sharp drop in IV after a known event (earnings, FDA approval). |
| Assignment | When you're forced to buy/sell shares (happens to option sellers). |
| Exercise | Choosing to use your option right to buy/sell shares. |
        """)

    st.markdown("---")
    st.info("Use the **🤖 Live Agent** tab to act on signals and the **💬 AI Chat** tab to ask questions!")
