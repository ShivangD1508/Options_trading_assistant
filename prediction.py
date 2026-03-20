"""
prediction.py
Uses technical indicators + a Random Forest classifier to predict whether
a stock's price will be HIGHER or LOWER N days from now.

Beginner note:
  - Technical indicators are math formulas applied to price/volume history.
  - RSI tells you if a stock is overbought or oversold.
  - MACD shows momentum — is the trend accelerating or slowing?
  - Bollinger Bands show how far price is from its average.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import ta                          # technical analysis library
import warnings
warnings.filterwarnings("ignore")

from market_data import get_price_history
from config import PREDICTION_LOOKBACK_DAYS, PREDICTION_HORIZON_DAYS, CONFIDENCE_THRESHOLD


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a set of technical indicators as feature columns to the OHLCV DataFrame.
    """
    # ── Trend indicators ──────────────────────────────────────────────────────
    df["sma_20"] = ta.trend.sma_indicator(df["Close"], window=20)
    df["sma_50"] = ta.trend.sma_indicator(df["Close"], window=50)
    df["ema_12"] = ta.trend.ema_indicator(df["Close"], window=12)
    df["ema_26"] = ta.trend.ema_indicator(df["Close"], window=26)
    df["macd"] = ta.trend.macd(df["Close"])
    df["macd_signal"] = ta.trend.macd_signal(df["Close"])
    df["macd_diff"] = ta.trend.macd_diff(df["Close"])
    df["adx"] = ta.trend.adx(df["High"], df["Low"], df["Close"])

    # ── Momentum indicators ───────────────────────────────────────────────────
    df["rsi"] = ta.momentum.rsi(df["Close"], window=14)
    df["stoch_k"] = ta.momentum.stoch(df["High"], df["Low"], df["Close"])
    df["cci"] = ta.trend.cci(df["High"], df["Low"], df["Close"])
    df["williams_r"] = ta.momentum.williams_r(df["High"], df["Low"], df["Close"])

    # ── Volatility indicators ─────────────────────────────────────────────────
    bb = ta.volatility.BollingerBands(df["Close"])
    df["bb_high"] = bb.bollinger_hband()
    df["bb_low"] = bb.bollinger_lband()
    df["bb_pct"] = bb.bollinger_pband()
    df["atr"] = ta.volatility.average_true_range(df["High"], df["Low"], df["Close"])

    # ── Volume indicators ─────────────────────────────────────────────────────
    df["obv"] = ta.volume.on_balance_volume(df["Close"], df["Volume"])
    df["vwap"] = ta.volume.volume_weighted_average_price(df["High"], df["Low"], df["Close"], df["Volume"])

    # ── Price-derived features ────────────────────────────────────────────────
    df["returns_1d"] = df["Close"].pct_change(1)
    df["returns_5d"] = df["Close"].pct_change(5)
    df["returns_10d"] = df["Close"].pct_change(10)
    df["high_low_ratio"] = df["High"] / df["Low"]
    df["close_open_ratio"] = df["Close"] / df["Open"]
    df["price_to_sma20"] = df["Close"] / df["sma_20"]
    df["price_to_sma50"] = df["Close"] / df["sma_50"]

    df.dropna(inplace=True)
    return df


def build_labels(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Create the prediction target: 1 if price is higher in `horizon` days, else 0.
    """
    df["future_close"] = df["Close"].shift(-horizon)
    df["target"] = (df["future_close"] > df["Close"]).astype(int)
    df.dropna(inplace=True)
    return df


FEATURE_COLS = [
    "sma_20", "sma_50", "ema_12", "ema_26",
    "macd", "macd_signal", "macd_diff", "adx",
    "rsi", "stoch_k", "cci", "williams_r",
    "bb_high", "bb_low", "bb_pct", "atr",
    "obv", "vwap",
    "returns_1d", "returns_5d", "returns_10d",
    "high_low_ratio", "close_open_ratio",
    "price_to_sma20", "price_to_sma50",
]


def train_model(ticker: str, horizon: int = PREDICTION_HORIZON_DAYS) -> dict:
    """
    Train a Random Forest model on historical data for `ticker`.

    Returns:
        dict with: model, scaler, accuracy, report, feature_importances
    """
    period = f"{PREDICTION_LOOKBACK_DAYS}d" if PREDICTION_LOOKBACK_DAYS <= 365 else "2y"
    df = get_price_history(ticker, period=period)

    df = add_technical_indicators(df)
    df = build_labels(df, horizon)

    X = df[FEATURE_COLS]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(X_train_s, y_train)

    preds = model.predict(X_test_s)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)

    # feature importance
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

    return {
        "ticker": ticker,
        "horizon_days": horizon,
        "model": model,
        "scaler": scaler,
        "accuracy": acc,
        "report": report,
        "feature_importances": importance,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


def predict_next(ticker: str, trained_result: dict = None) -> dict:
    """
    Predict the price direction for the next N days for `ticker`.

    If trained_result is None, it will train a fresh model first.

    Returns:
        dict with: direction ("UP" / "DOWN"), confidence, signal, explanation
    """
    if trained_result is None:
        trained_result = train_model(ticker)

    model = trained_result["model"]
    scaler = trained_result["scaler"]
    horizon = trained_result["horizon_days"]

    # Get the latest data
    df = get_price_history(ticker, period="6mo")
    df = add_technical_indicators(df)

    latest = df[FEATURE_COLS].iloc[-1:].values
    latest_s = scaler.transform(latest)

    proba = model.predict_proba(latest_s)[0]
    pred_class = model.predict(latest_s)[0]

    direction = "UP" if pred_class == 1 else "DOWN"
    confidence = float(proba[pred_class])

    # Derive a trading signal
    if confidence >= CONFIDENCE_THRESHOLD:
        signal = "BUY signal — consider CALL option" if direction == "UP" else "SELL signal — consider PUT option"
    else:
        signal = "LOW CONFIDENCE — no clear signal, stay out"

    # Human-readable explanation using key indicators
    last = df.iloc[-1]
    explanation = _explain(last, direction)

    return {
        "ticker": ticker,
        "current_price": round(float(df["Close"].iloc[-1]), 2),
        "direction": direction,
        "confidence": round(confidence * 100, 1),
        "horizon_days": horizon,
        "signal": signal,
        "model_accuracy": round(trained_result["accuracy"] * 100, 1),
        "explanation": explanation,
    }


def _explain(row: pd.Series, direction: str) -> str:
    """Generate a plain-English explanation of the top indicators."""
    lines = []
    rsi = row.get("rsi", 50)
    macd_diff = row.get("macd_diff", 0)
    bb_pct = row.get("bb_pct", 0.5)

    lines.append(f"RSI = {rsi:.1f} → {'Overbought (>70)' if rsi > 70 else 'Oversold (<30)' if rsi < 30 else 'Neutral'}")
    lines.append(f"MACD diff = {macd_diff:.3f} → {'Bullish momentum' if macd_diff > 0 else 'Bearish momentum'}")
    lines.append(f"Bollinger %B = {bb_pct:.2f} → {'Near upper band (high)' if bb_pct > 0.8 else 'Near lower band (low)' if bb_pct < 0.2 else 'Mid-range'}")
    return " | ".join(lines)
