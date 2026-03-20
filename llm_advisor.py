"""
llm_advisor.py
GPT-4o powered reasoning layer — explains signals, answers questions,
summarizes portfolio, and helps the user understand each trade.
"""
from openai import OpenAI
from config import OPENAI_API_KEY, OPENAI_MODEL

_client = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not OPENAI_API_KEY:
            raise ValueError("Set OPENAI_API_KEY in your .env file.")
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


SYSTEM_PROMPT = """
You are an expert options trading assistant and mentor for a beginner trader.
Your role is to:
1. Explain trading signals and strategies in plain, simple English.
2. Help the user understand the risk and reward of each trade.
3. Answer any options or stock market questions clearly.
4. Be honest about uncertainty — never overstate confidence.
5. Always include a brief risk warning for real-money trades.
6. Keep responses concise — the user reads them on Telegram.

Format your responses with clear sections when needed, but keep them short.
Never give financial advice — frame everything as educational analysis.
"""


def explain_signal(prediction: dict, strategies: list, portfolio_equity: float = None) -> str:
    """
    Ask GPT-4o to explain a trading signal in plain English for a beginner.

    Args:
        prediction:       output from prediction.predict_next()
        strategies:       output from options_advisor.recommend_strategy()
        portfolio_equity: current portfolio value (for position sizing context)
    """
    strat_names = [s["name"] for s in strategies]
    strat_desc = strategies[0]["description"] if strategies else "No strategy suggested."
    strat_reasoning = strategies[0].get("reasoning", "") if strategies else ""

    sizing_note = ""
    if portfolio_equity:
        max_risk = portfolio_equity * 0.02
        sizing_note = f"Portfolio equity: ${portfolio_equity:,.0f}. Max recommended risk per trade (2%): ${max_risk:,.0f}."

    prompt = f"""
A trading signal was detected. Explain this to a beginner trader in 4-6 sentences.

Signal Details:
- Ticker: {prediction['ticker']}
- Current Price: ${prediction['current_price']}
- Predicted Direction: {prediction['direction']} in {prediction['horizon_days']} days
- Model Confidence: {prediction['confidence']}%
- Model Historical Accuracy: {prediction['model_accuracy']}%
- Key Indicators: {prediction['explanation']}
- Recommended Strategy: {strat_names[0] if strat_names else 'N/A'}
- Strategy Description: {strat_desc}
- Why now: {strat_reasoning}
{sizing_note}

Explain:
1. What the signal means
2. Why the indicators support this
3. What the recommended strategy does
4. What could go wrong (risk)
5. Position sizing suggestion
Keep it simple and conversational — this person is learning.
"""

    return _chat(prompt)


def answer_question(question: str, context: dict = None) -> str:
    """
    Answer a user's trading question via Telegram.

    Args:
        question: the user's free-text question
        context:  optional dict with current market/portfolio context
    """
    context_str = ""
    if context:
        context_str = f"\nCurrent context: {context}"

    prompt = f"""
The user asks: "{question}"
{context_str}

Answer this options/trading question simply and clearly for a beginner.
If it involves real money decisions, remind them this is educational only.
Keep the answer under 200 words.
"""
    return _chat(prompt)


def summarize_portfolio(positions_df, options_df, portfolio: dict) -> str:
    """
    Generate a natural language portfolio summary.
    """
    pos_summary = positions_df.to_string() if not positions_df.empty else "No open stock positions."
    opt_summary = options_df.to_string() if not options_df.empty else "No open options positions."

    prompt = f"""
Summarize this trading portfolio for a beginner in plain English.
Be encouraging but honest about risks.

Portfolio:
- Total Equity: ${portfolio['equity']:,.2f}
- Buying Power: ${portfolio['buying_power']:,.2f}
- Today's P&L: ${portfolio['day_return']:+,.2f} ({portfolio['day_return_pct']:+.2f}%)

Stock Positions:
{pos_summary}

Options Positions:
{opt_summary}

Provide:
1. One-sentence overall health assessment
2. Any positions that look risky or notable
3. One actionable suggestion
Keep it under 150 words.
"""
    return _chat(prompt)


def evaluate_trade_risk(trade: dict, portfolio_equity: float) -> str:
    """
    Before sending an approval request, ask GPT-4o to assess trade risk.
    Returns a short risk assessment string.
    """
    prompt = f"""
Evaluate the risk of this options trade for a beginner trader.

Trade:
- Action: {trade.get('action')}
- Ticker: {trade.get('ticker')}
- Type: {trade.get('option_type', 'stock')}
- Strike: {trade.get('strike', 'N/A')}
- Expiry: {trade.get('expiry', 'N/A')}
- Estimated cost: ${trade.get('estimated_cost', 0):,.0f}
- Portfolio equity: ${portfolio_equity:,.0f}
- Position size: {trade.get('estimated_cost', 0) / portfolio_equity * 100:.1f}% of portfolio

In 2-3 sentences: Is this a reasonable trade size? What's the max loss?
What should the trader watch out for?
"""
    return _chat(prompt)


def _chat(prompt: str, max_tokens: int = 400) -> str:
    """Low-level GPT-4o call."""
    client = _get_client()
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.4,
    )
    return response.choices[0].message.content.strip()
