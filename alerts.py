"""
alerts.py
Sends trading signals and alerts via Telegram.
"""
import asyncio
import logging
from telegram import Bot
from telegram.error import TelegramError
from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

logger = logging.getLogger(__name__)


def _fmt_prediction_message(pred: dict) -> str:
    direction_emoji = "📈" if pred["direction"] == "UP" else "📉"
    signal_emoji = "✅" if "BUY" in pred["signal"] or "SELL" in pred["signal"] else "⚠️"

    return (
        f"{direction_emoji} *Options Signal — {pred['ticker']}*\n\n"
        f"💵 Price      : ${pred['current_price']}\n"
        f"🎯 Prediction : *{pred['direction']}* in {pred['horizon_days']} days\n"
        f"📊 Confidence : {pred['confidence']}%\n"
        f"🤖 Model Acc  : {pred['model_accuracy']}%\n\n"
        f"{signal_emoji} *Signal*: {pred['signal']}\n\n"
        f"🔍 *Key Indicators*:\n{pred['explanation']}\n\n"
        f"_Disclaimer: This is not financial advice. Always do your own research._"
    )


def _fmt_alert_message(ticker: str, alert_type: str, message: str) -> str:
    return (
        f"🔔 *Price Alert — {ticker}*\n\n"
        f"Type   : {alert_type}\n"
        f"Detail : {message}\n\n"
        f"_Options Trading Assistant_"
    )


async def _send_async(token: str, chat_id: str, text: str):
    bot = Bot(token=token)
    await bot.send_message(chat_id=chat_id, text=text, parse_mode="Markdown")


def send_telegram(message: str, token: str = None, chat_id: str = None) -> bool:
    """Send a raw message to Telegram. Returns True on success."""
    token = token or TELEGRAM_BOT_TOKEN
    chat_id = chat_id or TELEGRAM_CHAT_ID

    if not token or not chat_id:
        logger.warning("Telegram not configured. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env")
        return False

    try:
        asyncio.run(_send_async(token, chat_id, message))
        return True
    except TelegramError as e:
        logger.error(f"Telegram error: {e}")
        return False


def send_prediction_alert(prediction: dict) -> bool:
    """Send a formatted prediction signal to Telegram."""
    msg = _fmt_prediction_message(prediction)
    return send_telegram(msg)


def send_price_alert(ticker: str, alert_type: str, detail: str) -> bool:
    """Send a price alert to Telegram."""
    msg = _fmt_alert_message(ticker, alert_type, detail)
    return send_telegram(msg)


def check_price_alerts(quotes: list, thresholds: dict) -> list:
    """
    Check quotes against user-defined thresholds and return triggered alerts.

    thresholds: { "AAPL": {"above": 200, "below": 150}, "TSLA": {"above": 300} }
    quotes:     list of dicts from market_data.get_quote()

    Returns list of alert dicts.
    """
    triggered = []
    for q in quotes:
        ticker = q["ticker"]
        price = q["price"]
        rules = thresholds.get(ticker, {})

        if "above" in rules and price >= rules["above"]:
            triggered.append({
                "ticker": ticker,
                "type": "ABOVE threshold",
                "detail": f"Price ${price:.2f} crossed above your alert at ${rules['above']}",
                "price": price,
            })
        if "below" in rules and price <= rules["below"]:
            triggered.append({
                "ticker": ticker,
                "type": "BELOW threshold",
                "detail": f"Price ${price:.2f} crossed below your alert at ${rules['below']}",
                "price": price,
            })
    return triggered
