import yfinance as yf
import pandas as pd
import numpy as np
import time
import os

# ---------- Config ----------
symbols = [
    "TSLA","NVDA","AMD","META","AAPL","MSFT",
    "QQQ","IWM","SPY","AMZN","SMCI","GOOGL"
]
period = "60d"                         # intraday history limit on yfinance
intervals = ["5m","15m","30m","60m"]   # intraday granularities to test
thresholds = [0.001,0.002,0.003,0.005,0.010]  # 0.1%..1.0% from VWAP
initial_cash = 10000
slippage = 0.0005
commission = 0.001
sleep_between_downloads = 1.0          # be polite to Yahoo, avoid throttling
top_k = 5                               # top rows per symbol in summary

# ---------- Backtest ----------
def run_backtest(symbol, interval, threshold):
    df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)

    if df.empty or len(df) < 50:
        return None  # not enough data

    # Flatten possible MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna().copy()

    # VWAP: cumulative intraday; reset each day so VWAP makes sense for day-trading
    day = df.index.tz_localize(None).date
    df["p*v"] = df["Close"] * df["Volume"]
    df["cum_pv"] = df.groupby(day)["p*v"].cumsum()
    df["cum_v"]  = df.groupby(day)["Volume"].cumsum()
    df["vwap"]   = df["cum_pv"] / df["cum_v"]

    # Signals
    df["signal"] = 0
    df.loc[df["Close"] < df["vwap"] * (1 - threshold), "signal"] = 1    # Long
    df.loc[df["Close"] > df["vwap"] * (1 + threshold), "signal"] = -1   # Short

    # Backtest loop (1 unit, flip/flat with costs)
    cash, position = initial_cash, 0
    equity_curve = []

    for i in range(1, len(df)):
        price   = float(df["Close"].iloc[i])
        vwap_i  = float(df["vwap"].iloc[i])
        signal  = int(df["signal"].iloc[i])

        # exit if reverted to VWAP
        if position != 0 and ((position == 1 and price >= vwap_i) or (position == -1 and price <= vwap_i)):
            cash += position * price
            cash -= abs(position) * price * (slippage + commission)
            position = 0

        # enter new trade if flat and signal present
        if position == 0 and signal != 0:
            position = signal
            cash -= position * price
            cash -= abs(position) * price * (slippage + commission)

        equity_curve.append(cash + position * price)

    if not equity_curve:
        return None

    df_bt = df.iloc[1:].copy()
    df_bt["equity"] = equity_curve

    rets = df_bt["equity"].pct_change().dropna()
    sharpe = float((rets.mean() / (rets.std() + 1e-12)) * np.sqrt(252)) if not rets.empty else 0.0
    total_return = float((df_bt["equity"].iloc[-1] - initial_cash) / initial_cash * 100)
    max_dd = float(((df_bt["equity"] / df_bt["equity"].cummax()) - 1).min() * 100)

    trades = int((df_bt["signal"].diff().fillna(0) != 0).sum())  # rough trade count

    return {
        "symbol": symbol,
        "interval": interval,
        "threshold": threshold,
        "return_%": round(total_return, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_%": round(max_dd, 2),
        "trades": trades
    }

# ---------- Grid search across symbols ----------
all_results = []

for sym in symbols:
    print(f"\n=== Optimizing {sym} ===")
    for interval in intervals:
        for t in thresholds:
            try:
                res = run_backtest(sym, interval, t)
                if res:
                    all_results.append(res)
            except Exception as e:
                print(f"  Skipped {sym} {interval} t={t}: {e}")
            time.sleep(sleep_between_downloads)

df_results = pd.DataFrame(all_results).sort_values(by=["symbol","sharpe"], ascending=[True, False])

# ---------- Print summaries ----------
pd.set_option("display.max_rows", 200)
print("\nTop per symbol:")
for sym in symbols:
    best = df_results[df_results["symbol"] == sym].head(top_k)
    if not best.empty:
        print(f"\n{sym} best {top_k}:")
        print(best)

print("\nTop overall:")
print(df_results.sort_values(by="sharpe", ascending=False).head(20))

# ---------- Save CSV ----------
reports_dir = os.path.join(os.path.dirname(__file__), "reports")
os.makedirs(reports_dir, exist_ok=True)
out_csv = os.path.join(reports_dir, "vwap_optimization_results.csv")
df_results.to_csv(out_csv, index=False)
print(f"\n✅ Saved full results to {out_csv}")
