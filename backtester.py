"""
backtester.py
Simple pandas-based backtester for options-adjacent stock strategies.

What is backtesting?
  Backtesting means: "If I had followed this strategy in the past, how much
  money would I have made or lost?" It does NOT guarantee future performance,
  but it helps you understand whether a strategy has a historical edge.
"""
import pandas as pd
import numpy as np
from market_data import get_price_history
from prediction import add_technical_indicators
from config import BACKTEST_START, BACKTEST_END, INITIAL_CAPITAL


def backtest_simple_signal(
    ticker: str,
    start: str = BACKTEST_START,
    end: str = BACKTEST_END,
    capital: float = INITIAL_CAPITAL,
    strategy: str = "rsi_momentum",
) -> dict:
    """
    Backtest a simple signal-based strategy on a stock.

    Strategies:
      'rsi_momentum'  — Buy when RSI < 35 (oversold), sell when RSI > 65.
      'macd_crossover' — Buy when MACD crosses above signal line.
      'sma_crossover'  — Buy when 20-day SMA crosses above 50-day SMA.

    Returns dict with: trades, equity_curve, total_return, win_rate, max_drawdown
    """
    df = get_price_history(ticker, period="5y", interval="1d")
    df = df[df.index >= pd.Timestamp(start)]
    df = df[df.index <= pd.Timestamp(end)]
    df = add_technical_indicators(df)

    if strategy == "rsi_momentum":
        df = _apply_rsi_strategy(df)
    elif strategy == "macd_crossover":
        df = _apply_macd_strategy(df)
    elif strategy == "sma_crossover":
        df = _apply_sma_strategy(df)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    trades, equity_curve = _simulate_trades(df, capital)

    if not trades:
        return {"error": "No trades were generated in this period."}

    trades_df = pd.DataFrame(trades)
    wins = trades_df[trades_df["pnl"] > 0]
    losses = trades_df[trades_df["pnl"] <= 0]

    total_return = (equity_curve[-1] - capital) / capital * 100
    win_rate = len(wins) / len(trades_df) * 100 if trades else 0
    avg_win = wins["pnl_pct"].mean() if len(wins) else 0
    avg_loss = losses["pnl_pct"].mean() if len(losses) else 0
    max_dd = _max_drawdown(equity_curve)

    return {
        "ticker": ticker,
        "strategy": strategy,
        "start": start,
        "end": end,
        "initial_capital": capital,
        "final_capital": round(equity_curve[-1], 2),
        "total_return_pct": round(total_return, 2),
        "num_trades": len(trades_df),
        "win_rate_pct": round(win_rate, 1),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "trades": trades_df,
        "equity_curve": equity_curve,
        "dates": list(df.index),
    }


def _apply_rsi_strategy(df):
    df["signal"] = 0
    df.loc[df["rsi"] < 35, "signal"] = 1   # BUY
    df.loc[df["rsi"] > 65, "signal"] = -1  # SELL
    return df


def _apply_macd_strategy(df):
    df["signal"] = 0
    # Buy when MACD crosses above signal line
    prev_diff = df["macd_diff"].shift(1)
    df.loc[(df["macd_diff"] > 0) & (prev_diff <= 0), "signal"] = 1   # BUY
    df.loc[(df["macd_diff"] < 0) & (prev_diff >= 0), "signal"] = -1  # SELL
    return df


def _apply_sma_strategy(df):
    df["signal"] = 0
    prev_sma20 = df["sma_20"].shift(1)
    prev_sma50 = df["sma_50"].shift(1)
    # Buy when 20-SMA crosses above 50-SMA
    df.loc[(df["sma_20"] > df["sma_50"]) & (prev_sma20 <= prev_sma50), "signal"] = 1
    # Sell when 20-SMA crosses below 50-SMA
    df.loc[(df["sma_20"] < df["sma_50"]) & (prev_sma20 >= prev_sma50), "signal"] = -1
    return df


def _simulate_trades(df, capital):
    equity = capital
    equity_curve = [capital]
    trades = []
    position = None  # {"entry_price": x, "entry_date": d, "shares": n}

    for i, (date, row) in enumerate(df.iterrows()):
        price = row["Close"]
        signal = row.get("signal", 0)

        if signal == 1 and position is None:
            shares = int(equity // price)
            if shares > 0:
                position = {"entry_price": price, "entry_date": date, "shares": shares}
                equity -= shares * price

        elif signal == -1 and position is not None:
            proceeds = position["shares"] * price
            pnl = proceeds - position["shares"] * position["entry_price"]
            pnl_pct = (price - position["entry_price"]) / position["entry_price"] * 100
            equity += proceeds
            trades.append({
                "entry_date": position["entry_date"],
                "exit_date": date,
                "entry_price": round(position["entry_price"], 2),
                "exit_price": round(price, 2),
                "shares": position["shares"],
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct, 2),
            })
            position = None

        # Mark open position value in equity
        if position:
            open_value = position["shares"] * price
            equity_curve.append(equity + open_value)
        else:
            equity_curve.append(equity)

    # Close any open position at last price
    if position:
        price = df["Close"].iloc[-1]
        proceeds = position["shares"] * price
        pnl = proceeds - position["shares"] * position["entry_price"]
        pnl_pct = (price - position["entry_price"]) / position["entry_price"] * 100
        equity += proceeds
        trades.append({
            "entry_date": position["entry_date"],
            "exit_date": df.index[-1],
            "entry_price": round(position["entry_price"], 2),
            "exit_price": round(price, 2),
            "shares": position["shares"],
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
        })
        equity_curve[-1] = equity

    return trades, equity_curve


def _max_drawdown(equity_curve: list) -> float:
    peak = equity_curve[0]
    max_dd = 0
    for val in equity_curve:
        if val > peak:
            peak = val
        dd = (peak - val) / peak * 100
        if dd > max_dd:
            max_dd = dd
    return max_dd


def format_backtest_summary(result: dict) -> str:
    """Return a human-readable summary of backtest results."""
    if "error" in result:
        return f"Backtest error: {result['error']}"

    lines = [
        f"=== Backtest: {result['ticker']} | Strategy: {result['strategy']} ===",
        f"Period      : {result['start']} → {result['end']}",
        f"Capital     : ${result['initial_capital']:,.0f} → ${result['final_capital']:,.0f}",
        f"Total Return: {result['total_return_pct']:+.2f}%",
        f"# Trades    : {result['num_trades']}",
        f"Win Rate    : {result['win_rate_pct']:.1f}%",
        f"Avg Win     : {result['avg_win_pct']:+.2f}%  |  Avg Loss: {result['avg_loss_pct']:+.2f}%",
        f"Max Drawdown: -{result['max_drawdown_pct']:.2f}%",
    ]
    return "\n".join(lines)
