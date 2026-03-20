"""
robinhood.py
Robinhood account access and order execution via robin_stocks.

Security notes:
  - Credentials are loaded from .env — never hardcode them.
  - Robinhood uses MFA (SMS or authenticator app). On first login you'll
    be prompted for the OTP code. Subsequent logins use a stored token.
  - All order functions have dry_run=True by default so nothing executes
    until you explicitly pass dry_run=False.
"""
import robin_stocks.robinhood as rh
import pandas as pd
from datetime import datetime, date
import logging

from config import ROBINHOOD_USERNAME, ROBINHOOD_PASSWORD

logger = logging.getLogger(__name__)
_logged_in = False


# ─── Authentication ───────────────────────────────────────────────────────────

def login() -> bool:
    """
    Log in to Robinhood. Handles MFA automatically (prompts in terminal on
    first run, then caches the token in ~/.tokens/).
    Returns True on success.
    """
    global _logged_in
    if _logged_in:
        return True
    if not ROBINHOOD_USERNAME or not ROBINHOOD_PASSWORD:
        raise ValueError("Set ROBINHOOD_USERNAME and ROBINHOOD_PASSWORD in your .env file.")
    try:
        rh.login(ROBINHOOD_USERNAME, ROBINHOOD_PASSWORD)
        _logged_in = True
        logger.info("Robinhood login successful.")
        return True
    except Exception as e:
        logger.error(f"Robinhood login failed: {e}")
        raise


def logout():
    global _logged_in
    rh.logout()
    _logged_in = False


# ─── Portfolio & account ──────────────────────────────────────────────────────

def get_portfolio() -> dict:
    """
    Return a summary of your Robinhood account.

    Returns dict with: equity, buying_power, cash, portfolio_value,
                       day_return, day_return_pct, total_return_pct
    """
    login()
    portfolio = rh.profiles.load_portfolio_profile()
    account = rh.profiles.load_account_profile()

    equity = float(portfolio.get("equity") or 0)
    prev_equity = float(portfolio.get("equity_previous_close") or equity)
    day_return = equity - prev_equity
    day_return_pct = (day_return / prev_equity * 100) if prev_equity else 0

    return {
        "equity": round(equity, 2),
        "buying_power": round(float(account.get("buying_power") or 0), 2),
        "cash": round(float(account.get("cash") or 0), 2),
        "day_return": round(day_return, 2),
        "day_return_pct": round(day_return_pct, 2),
        "withdrawable_amount": round(float(account.get("cash_available_for_withdrawal") or 0), 2),
    }


def get_positions() -> pd.DataFrame:
    """
    Return all open stock positions as a DataFrame.
    Columns: ticker, quantity, avg_cost, current_price, market_value, unrealized_pnl, pnl_pct
    """
    login()
    positions = rh.account.build_holdings()
    rows = []
    for ticker, data in positions.items():
        qty = float(data.get("quantity", 0))
        avg = float(data.get("average_buy_price", 0))
        price = float(data.get("price", 0))
        value = qty * price
        pnl = (price - avg) * qty
        pnl_pct = ((price - avg) / avg * 100) if avg else 0
        rows.append({
            "ticker": ticker,
            "quantity": qty,
            "avg_cost": round(avg, 2),
            "current_price": round(price, 2),
            "market_value": round(value, 2),
            "unrealized_pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
        })
    return pd.DataFrame(rows)


def get_options_positions() -> pd.DataFrame:
    """
    Return all open options positions.
    """
    login()
    opts = rh.options.get_open_option_positions()
    rows = []
    for o in opts:
        rows.append({
            "ticker": o.get("chain_symbol", ""),
            "type": o.get("type", ""),
            "strike": float(o.get("strike_price") or 0),
            "expiry": o.get("expiration_date", ""),
            "quantity": float(o.get("quantity") or 0),
            "avg_cost": round(float(o.get("average_price") or 0), 2),
        })
    return pd.DataFrame(rows)


def get_open_orders() -> list:
    """Return list of pending/open orders."""
    login()
    orders = rh.orders.get_all_open_stock_orders()
    option_orders = rh.orders.get_all_open_option_orders()
    return {"stock_orders": orders, "option_orders": option_orders}


def get_todays_pnl() -> dict:
    """Calculate today's realized + unrealized P&L."""
    login()
    p = get_portfolio()
    return {
        "day_return": p["day_return"],
        "day_return_pct": p["day_return_pct"],
        "equity": p["equity"],
    }


# ─── Stock orders ─────────────────────────────────────────────────────────────

def buy_stock(ticker: str, amount_usd: float, dry_run: bool = True) -> dict:
    """
    Buy a stock using a dollar amount (fractional shares supported).

    Args:
        ticker:     e.g. "AAPL"
        amount_usd: dollar amount to spend, e.g. 200.0
        dry_run:    if True, simulates the order without executing it

    Returns dict with order details or simulation info.
    """
    login()
    if dry_run:
        return {"status": "DRY RUN", "action": "BUY", "ticker": ticker, "amount_usd": amount_usd}

    order = rh.orders.order_buy_fractional_by_price(
        ticker,
        amount_usd,
        timeInForce="gfd",    # good for day
        extendedHours=False,
    )
    return _parse_order(order, "BUY", ticker)


def sell_stock(ticker: str, quantity: float, dry_run: bool = True) -> dict:
    """
    Sell shares of a stock.

    Args:
        ticker:   stock symbol
        quantity: number of shares (can be fractional)
        dry_run:  if True, simulates without executing
    """
    login()
    if dry_run:
        return {"status": "DRY RUN", "action": "SELL", "ticker": ticker, "quantity": quantity}

    order = rh.orders.order_sell_fractional_by_quantity(
        ticker,
        quantity,
        timeInForce="gfd",
    )
    return _parse_order(order, "SELL", ticker)


# ─── Options orders ───────────────────────────────────────────────────────────

def buy_option(
    ticker: str,
    expiry: str,
    strike: float,
    option_type: str,
    quantity: int = 1,
    dry_run: bool = True,
) -> dict:
    """
    Buy an options contract.

    Args:
        ticker:      stock symbol, e.g. "AAPL"
        expiry:      "YYYY-MM-DD"
        strike:      strike price, e.g. 155.0
        option_type: "call" or "put"
        quantity:    number of contracts (1 contract = 100 shares)
        dry_run:     if True, simulates without executing

    Returns dict with order result.
    """
    login()
    if dry_run:
        return {
            "status": "DRY RUN",
            "action": f"BUY {option_type.upper()}",
            "ticker": ticker,
            "strike": strike,
            "expiry": expiry,
            "quantity": quantity,
        }

    order = rh.orders.order_buy_option_limit(
        "open",
        "debit",
        _get_option_market_price(ticker, expiry, strike, option_type),
        ticker,
        quantity,
        expiry,
        strike,
        optionType=option_type,
        timeInForce="gfd",
    )
    return _parse_order(order, f"BUY {option_type.upper()}", ticker)


def sell_option(
    ticker: str,
    expiry: str,
    strike: float,
    option_type: str,
    quantity: int = 1,
    dry_run: bool = True,
) -> dict:
    """
    Sell (close) an existing options position.
    """
    login()
    if dry_run:
        return {
            "status": "DRY RUN",
            "action": f"SELL {option_type.upper()}",
            "ticker": ticker,
            "strike": strike,
            "expiry": expiry,
            "quantity": quantity,
        }

    order = rh.orders.order_sell_option_limit(
        "close",
        "credit",
        _get_option_market_price(ticker, expiry, strike, option_type),
        ticker,
        quantity,
        expiry,
        strike,
        optionType=option_type,
        timeInForce="gfd",
    )
    return _parse_order(order, f"SELL {option_type.upper()}", ticker)


def cancel_order(order_id: str) -> dict:
    """Cancel a pending order by ID."""
    login()
    result = rh.orders.cancel_stock_order(order_id)
    return result or {"status": "cancelled", "order_id": order_id}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_option_market_price(ticker, expiry, strike, option_type) -> float:
    """Fetch the current market ask price for an option contract."""
    data = rh.options.get_option_market_data(ticker, expiry, str(strike), option_type)
    if data and isinstance(data, list) and data[0]:
        return float(data[0].get("ask_price") or data[0].get("adjusted_mark_price") or 0)
    return 0.01


def _parse_order(order: dict, action: str, ticker: str) -> dict:
    """Parse a robin_stocks order response into a clean dict."""
    if not order:
        return {"status": "ERROR", "message": "Empty response from Robinhood"}
    return {
        "status": order.get("state", "unknown"),
        "action": action,
        "ticker": ticker,
        "order_id": order.get("id", ""),
        "price": order.get("price") or order.get("average_price"),
        "quantity": order.get("quantity") or order.get("processed_quantity"),
        "created_at": order.get("created_at", ""),
    }


def is_market_open() -> bool:
    """Check if US stock market is currently open."""
    now = datetime.now()
    # Monday=0 ... Friday=4
    if now.weekday() >= 5:
        return False
    market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
    return market_open <= now <= market_close
