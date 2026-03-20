"""
market_data.py
Fetches stock price history, real-time quotes, and options chains via yfinance.
"""
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


def get_price_history(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """
    Download OHLCV price history for a ticker.

    Args:
        ticker:   e.g. "AAPL"
        period:   "1d","5d","1mo","3mo","6mo","1y","2y","5y","max"
        interval: "1m","5m","15m","1h","1d","1wk","1mo"

    Returns:
        DataFrame with columns: Open, High, Low, Close, Volume
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)
    df.index = pd.to_datetime(df.index)
    df.dropna(inplace=True)
    return df


def get_quote(ticker: str) -> dict:
    """
    Get a snapshot of current price info for a ticker.

    Returns dict with: price, open, high, low, volume, market_cap, pe_ratio,
    52w_high, 52w_low, name, sector
    """
    stock = yf.Ticker(ticker)
    info = stock.info
    return {
        "ticker": ticker.upper(),
        "name": info.get("longName", ticker),
        "price": info.get("currentPrice") or info.get("regularMarketPrice", 0),
        "open": info.get("open", 0),
        "high": info.get("dayHigh", 0),
        "low": info.get("dayLow", 0),
        "volume": info.get("volume", 0),
        "market_cap": info.get("marketCap", 0),
        "pe_ratio": info.get("trailingPE", None),
        "52w_high": info.get("fiftyTwoWeekHigh", 0),
        "52w_low": info.get("fiftyTwoWeekLow", 0),
        "sector": info.get("sector", "N/A"),
        "beta": info.get("beta", None),
    }


def get_options_chain(ticker: str, expiry: str = None) -> dict:
    """
    Fetch the options chain (calls + puts) for a ticker.

    Args:
        ticker: stock symbol
        expiry: expiration date string "YYYY-MM-DD". If None, uses nearest expiry.

    Returns:
        dict with keys: 'expiry', 'calls' (DataFrame), 'puts' (DataFrame),
                        'spot_price', 'available_expiries'
    """
    stock = yf.Ticker(ticker)
    expiries = stock.options

    if not expiries:
        return {"error": f"No options data found for {ticker}"}

    if expiry is None:
        expiry = expiries[0]  # nearest expiry

    if expiry not in expiries:
        return {"error": f"Expiry {expiry} not available. Choose from: {list(expiries[:8])}"}

    chain = stock.option_chain(expiry)
    spot = get_quote(ticker)["price"]

    return {
        "expiry": expiry,
        "spot_price": spot,
        "available_expiries": list(expiries[:12]),   # show next 12 expiries
        "calls": chain.calls,
        "puts": chain.puts,
    }


def get_multiple_quotes(tickers: list) -> pd.DataFrame:
    """
    Batch fetch quotes for a list of tickers. Returns a summary DataFrame.
    """
    rows = []
    for t in tickers:
        try:
            q = get_quote(t)
            rows.append(q)
        except Exception:
            pass
    return pd.DataFrame(rows)


def get_market_movers() -> dict:
    """
    Return a quick summary of major index levels (SPY, QQQ, DIA, VIX).
    """
    indices = {"S&P 500": "SPY", "Nasdaq": "QQQ", "Dow Jones": "DIA", "VIX": "^VIX"}
    result = {}
    for name, sym in indices.items():
        try:
            q = get_quote(sym)
            result[name] = {"symbol": sym, "price": q["price"]}
        except Exception:
            pass
    return result
