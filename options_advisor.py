"""
options_advisor.py
Suggests options strategies based on market conditions and prediction signals.

Beginner glossary (auto-included in explanations):
  Call option  — right to BUY 100 shares at the strike price before expiry
  Put option   — right to SELL 100 shares at the strike price before expiry
  Strike price — the price at which you can exercise the option
  Premium      — the price you pay to buy the option contract
  Expiry date  — the date the option contract expires
  ITM          — In The Money (option has intrinsic value)
  OTM          — Out of The Money (option has no intrinsic value yet)
  IV           — Implied Volatility (market's expectation of future price swings)
"""
import pandas as pd
import numpy as np
from market_data import get_options_chain, get_quote
from config import RISK_FREE_RATE


# ─── Black-Scholes helpers ───────────────────────────────────────────────────

def _bs_d1(S, K, T, r, sigma):
    return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))


def _norm_cdf(x):
    from scipy.stats import norm
    return norm.cdf(x)


def black_scholes_price(S, K, T, r, sigma, option_type="call") -> float:
    """
    Calculate Black-Scholes theoretical price for an option.

    S     = current stock price
    K     = strike price
    T     = time to expiry in years  (e.g. 30 days = 30/365)
    r     = risk-free rate  (e.g. 0.05 for 5%)
    sigma = implied volatility  (e.g. 0.30 for 30%)
    """
    if T <= 0 or sigma <= 0:
        return max(S - K, 0) if option_type == "call" else max(K - S, 0)
    d1 = _bs_d1(S, K, T, r, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return S * _norm_cdf(d1) - K * np.exp(-r * T) * _norm_cdf(d2)
    else:
        return K * np.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)


def compute_greeks(S, K, T, r, sigma, option_type="call") -> dict:
    """
    Compute option Greeks (Delta, Gamma, Theta, Vega).

    Delta  — how much the option price changes per $1 move in the stock
    Gamma  — rate of change of Delta
    Theta  — time decay per day (options lose value as expiry approaches)
    Vega   — sensitivity to a 1% change in implied volatility
    """
    from scipy.stats import norm
    if T <= 0 or sigma <= 0:
        return {"delta": 0, "gamma": 0, "theta": 0, "vega": 0}

    d1 = _bs_d1(S, K, T, r, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    nd1 = norm.pdf(d1)

    gamma = nd1 / (S * sigma * np.sqrt(T))
    vega = S * nd1 * np.sqrt(T) / 100   # per 1% change in IV

    if option_type == "call":
        delta = norm.cdf(d1)
        theta = (-S * nd1 * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        delta = norm.cdf(d1) - 1
        theta = (-S * nd1 * sigma / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365

    return {
        "delta": round(delta, 4),
        "gamma": round(gamma, 6),
        "theta": round(theta, 4),
        "vega": round(vega, 4),
    }


# ─── Strategy advisor ────────────────────────────────────────────────────────

STRATEGIES = {
    "long_call": {
        "name": "Long Call",
        "outlook": "Bullish",
        "risk": "Limited (premium paid)",
        "reward": "Unlimited",
        "description": "Buy a call option. Profit if stock rises above strike + premium by expiry.",
        "best_for": "Strong bullish signal with moderate IV. Good for beginners.",
    },
    "long_put": {
        "name": "Long Put",
        "outlook": "Bearish",
        "risk": "Limited (premium paid)",
        "reward": "Large (stock can only fall to 0)",
        "description": "Buy a put option. Profit if stock falls below strike - premium by expiry.",
        "best_for": "Strong bearish signal. Also used as insurance on stocks you own.",
    },
    "covered_call": {
        "name": "Covered Call",
        "outlook": "Neutral to slightly bullish",
        "risk": "You own the stock — risk is stock falling",
        "reward": "Premium collected + limited upside",
        "description": "Own 100 shares, sell a call against them to collect premium income.",
        "best_for": "You already own the stock and want extra income.",
    },
    "cash_secured_put": {
        "name": "Cash-Secured Put",
        "outlook": "Neutral to slightly bullish",
        "risk": "Limited to strike price - premium",
        "reward": "Premium collected",
        "description": "Sell a put option with cash reserved to buy the stock if assigned.",
        "best_for": "You want to own the stock at a lower price and earn premium while waiting.",
    },
    "bull_call_spread": {
        "name": "Bull Call Spread",
        "outlook": "Moderately bullish",
        "risk": "Limited (net premium paid)",
        "reward": "Limited (spread width - premium)",
        "description": "Buy a lower-strike call, sell a higher-strike call. Cheaper than a naked call.",
        "best_for": "Bullish but want to reduce cost. Capped upside.",
    },
    "bear_put_spread": {
        "name": "Bear Put Spread",
        "outlook": "Moderately bearish",
        "risk": "Limited (net premium paid)",
        "reward": "Limited (spread width - premium)",
        "description": "Buy a higher-strike put, sell a lower-strike put.",
        "best_for": "Bearish but want to reduce cost. Capped profit.",
    },
}


def recommend_strategy(prediction: dict, iv_percentile: float = 50) -> list:
    """
    Recommend options strategies based on the prediction signal and IV.

    Args:
        prediction:    output of prediction.predict_next()
        iv_percentile: 0-100, where current IV sits vs past year (50 = average)

    Returns:
        List of recommended strategy dicts with reasoning.
    """
    direction = prediction.get("direction", "UP")
    confidence = prediction.get("confidence", 50)
    recommendations = []

    high_iv = iv_percentile > 60
    low_iv = iv_percentile < 40

    if direction == "UP":
        if low_iv:
            # Cheap options → buying is attractive
            rec = STRATEGIES["long_call"].copy()
            rec["reasoning"] = (
                f"Model predicts UP with {confidence}% confidence. "
                f"IV is LOW ({iv_percentile}th percentile) — options are cheap, "
                "making buying a call attractive."
            )
            recommendations.append(rec)

        rec = STRATEGIES["bull_call_spread"].copy()
        rec["reasoning"] = (
            f"Model predicts UP with {confidence}% confidence. "
            "A bull call spread reduces cost vs a naked call."
        )
        recommendations.append(rec)

        if not high_iv:
            rec = STRATEGIES["cash_secured_put"].copy()
            rec["reasoning"] = (
                "Selling a cash-secured put lets you collect premium "
                "while waiting to buy the stock at a lower price."
            )
            recommendations.append(rec)

    else:  # DOWN
        if low_iv:
            rec = STRATEGIES["long_put"].copy()
            rec["reasoning"] = (
                f"Model predicts DOWN with {confidence}% confidence. "
                "IV is LOW — buying a put is relatively cheap."
            )
            recommendations.append(rec)

        rec = STRATEGIES["bear_put_spread"].copy()
        rec["reasoning"] = (
            f"Model predicts DOWN with {confidence}% confidence. "
            "A bear put spread limits cost vs a naked put."
        )
        recommendations.append(rec)

    # Always mention covered call as an income strategy if neutral
    if 45 <= confidence <= 60:
        rec = STRATEGIES["covered_call"].copy()
        rec["reasoning"] = (
            "Confidence is moderate — consider a covered call to earn "
            "premium while the stock moves sideways."
        )
        recommendations.append(rec)

    return recommendations


def find_good_strikes(ticker: str, direction: str, expiry: str = None) -> dict:
    """
    From the live options chain, find sensible strike prices to trade.

    For calls: look for slightly OTM calls (5-10% above spot).
    For puts:  look for slightly OTM puts (5-10% below spot).
    """
    chain_data = get_options_chain(ticker, expiry)
    if "error" in chain_data:
        return chain_data

    spot = chain_data["spot_price"]
    expiry = chain_data["expiry"]

    if direction == "UP":
        calls = chain_data["calls"].copy()
        calls = calls[calls["strike"] >= spot * 0.98]   # at or above spot
        calls = calls[calls["strike"] <= spot * 1.12]   # not too far OTM
        calls = calls.sort_values("volume", ascending=False)
        top = calls.head(5)[["strike", "lastPrice", "bid", "ask", "volume", "openInterest", "impliedVolatility"]]
        return {
            "type": "CALL",
            "expiry": expiry,
            "spot_price": spot,
            "suggested_strikes": top.to_dict("records"),
            "tip": "Higher open interest = more liquid (easier to buy/sell). "
                   "Look for bid-ask spread < $0.20 for tight fills.",
        }
    else:
        puts = chain_data["puts"].copy()
        puts = puts[puts["strike"] <= spot * 1.02]
        puts = puts[puts["strike"] >= spot * 0.88]
        puts = puts.sort_values("volume", ascending=False)
        top = puts.head(5)[["strike", "lastPrice", "bid", "ask", "volume", "openInterest", "impliedVolatility"]]
        return {
            "type": "PUT",
            "expiry": expiry,
            "spot_price": spot,
            "suggested_strikes": top.to_dict("records"),
            "tip": "Higher open interest = more liquid. "
                   "Look for bid-ask spread < $0.20 for tight fills.",
        }


def explain_option_contract(row: dict, spot: float, option_type: str) -> str:
    """
    Plain-English explanation of a specific option contract.
    """
    strike = row.get("strike", 0)
    premium = row.get("lastPrice", row.get("ask", 0))
    iv = row.get("impliedVolatility", 0)
    breakeven = strike + premium if option_type == "call" else strike - premium
    itm = spot > strike if option_type == "call" else spot < strike

    lines = [
        f"Strike: ${strike}  |  Premium: ${premium:.2f} per share  |  Cost per contract: ${premium*100:.0f}",
        f"Breakeven at expiry: ${breakeven:.2f}  ({'ITM' if itm else 'OTM'} right now)",
        f"Implied Volatility: {iv*100:.1f}%",
        f"You PROFIT if stock is {'above' if option_type == 'call' else 'below'} ${breakeven:.2f} at expiry.",
        f"Max loss = ${premium*100:.0f} (the premium you paid, if the option expires worthless).",
    ]
    return "\n".join(lines)
