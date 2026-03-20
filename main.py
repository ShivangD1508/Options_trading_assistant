"""
main.py
CLI entry point for the Options Trading Assistant.
Run: python main.py
Or launch the full dashboard: streamlit run dashboard.py
"""
import sys
from market_data import get_quote, get_options_chain
from prediction import train_model, predict_next
from options_advisor import recommend_strategy, find_good_strikes
from backtester import backtest_simple_signal, format_backtest_summary
from alerts import send_prediction_alert


def main():
    print("\n" + "="*55)
    print("     📈 Options Trading Assistant — CLI Mode")
    print("="*55)
    print("For the full dashboard, run:  streamlit run dashboard.py\n")

    while True:
        print("\nWhat would you like to do?")
        print("  1. Get a stock quote")
        print("  2. Run AI prediction")
        print("  3. Get options strategy recommendation")
        print("  4. View options chain")
        print("  5. Run backtest")
        print("  6. Launch dashboard (opens browser)")
        print("  0. Exit")

        choice = input("\nEnter choice: ").strip()

        if choice == "0":
            print("Goodbye!")
            sys.exit(0)

        elif choice == "1":
            ticker = input("Enter ticker (e.g. AAPL): ").upper().strip()
            q = get_quote(ticker)
            print(f"\n{q['name']} ({q['ticker']})")
            print(f"  Price : ${q['price']}")
            print(f"  High  : ${q['high']}  |  Low: ${q['low']}")
            print(f"  52W H : ${q['52w_high']}  |  52W L: ${q['52w_low']}")
            print(f"  Volume: {q['volume']:,}")
            print(f"  Sector: {q['sector']}")

        elif choice == "2":
            ticker = input("Enter ticker: ").upper().strip()
            horizon = int(input("Prediction horizon in days (e.g. 5): ") or "5")
            print(f"\nTraining model on {ticker}... (this may take 10-30 seconds)")
            trained = train_model(ticker, horizon=horizon)
            pred = predict_next(ticker, trained_result=trained)

            print(f"\n{'='*40}")
            print(f"  {ticker} — {pred['direction']} in {horizon} days")
            print(f"  Confidence   : {pred['confidence']}%")
            print(f"  Model Acc    : {pred['model_accuracy']}%")
            print(f"  Signal       : {pred['signal']}")
            print(f"  Indicators   : {pred['explanation']}")
            print(f"{'='*40}")

            alert = input("\nSend to Telegram? (y/n): ").lower()
            if alert == "y":
                ok = send_prediction_alert(pred)
                print("Sent!" if ok else "Failed — check .env Telegram config")

        elif choice == "3":
            ticker = input("Enter ticker: ").upper().strip()
            direction = input("Your outlook — UP or DOWN? ").upper().strip()
            iv = int(input("IV percentile 0-100 (50 = average, unsure = 50): ") or "50")
            pred_mock = {"direction": direction, "confidence": 70, "signal": ""}
            strategies = recommend_strategy(pred_mock, iv)
            for s in strategies:
                print(f"\n🎯 {s['name']}")
                print(f"   {s['description']}")
                print(f"   Why now: {s['reasoning']}")
                print(f"   Risk: {s['risk']} | Reward: {s['reward']}")

        elif choice == "4":
            ticker = input("Enter ticker: ").upper().strip()
            expiry = input("Expiry date YYYY-MM-DD (blank = nearest): ").strip() or None
            data = get_options_chain(ticker, expiry)
            if "error" in data:
                print(f"Error: {data['error']}")
            else:
                print(f"\nSpot: ${data['spot_price']} | Expiry: {data['expiry']}")
                print(f"Available expiries: {data['available_expiries']}")
                print("\nTop 5 Calls:")
                print(data["calls"][["strike", "lastPrice", "bid", "ask", "volume", "openInterest"]].head(5).to_string())
                print("\nTop 5 Puts:")
                print(data["puts"][["strike", "lastPrice", "bid", "ask", "volume", "openInterest"]].head(5).to_string())

        elif choice == "5":
            ticker = input("Enter ticker: ").upper().strip()
            strategy = input("Strategy (rsi_momentum / macd_crossover / sma_crossover): ").strip() or "rsi_momentum"
            start = input("Start date YYYY-MM-DD (default 2022-01-01): ").strip() or "2022-01-01"
            end = input("End date YYYY-MM-DD (default 2024-01-01): ").strip() or "2024-01-01"
            capital = float(input("Starting capital $ (default 10000): ").strip() or "10000")
            print(f"\nRunning backtest...")
            result = backtest_simple_signal(ticker, start, end, capital, strategy)
            print(format_backtest_summary(result))

        elif choice == "6":
            import subprocess
            subprocess.Popen(["streamlit", "run", "dashboard.py"])
            print("Opening dashboard in your browser...")

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
