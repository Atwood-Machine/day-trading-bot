# backtesting/backtest_vwap_enhanced2.py
import yfinance as yf
import pandas as pd
import numpy as np
import os
import time
from datetime import time as dtime

# ============ CONFIG ============
symbols = ["META", "NVDA", "TSLA", "AMD"]  # add/remove tickers here
period = "60d"
interval = "15m"           # try "15m" or "30m"
band = 0.010               # 1.5% from VWAP to trigger
vol_mult = 1.1             # volume must be > 1.2x rolling average
vol_window = 20
atr_window = 14
atr_stop_mult = 0.75       # stop at 0.75 * ATR
tp_mult = 1.2              # take-profit at 1.0 * ATR (set to 0 to disable TP)
cooldown_bars = 2
max_trades_per_day = 6
risk_per_trade = 100.0     # $ risk per trade (ATR sizing)
initial_cash = 10000.0
slippage = 0.0005
commission = 0.001
trade_start_et = dtime(10, 15)
trade_end_et   = dtime(15, 30)
sleep_between_downloads = 1.0  # be polite to Yahoo

# ============ HELPERS ============
def download_bars(symbol, period, interval):
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna().copy()

def add_features(df, vol_window=20, atr_window=14):
    # New York session times for filters
    ts = df.index.tz_convert("America/New_York") if df.index.tz is not None else df.index.tz_localize("America/New_York")
    df = df.copy()
    df["ny_time"] = ts.time
    day_key = ts.date

    # Daily VWAP (reset each day)
    df["pv"] = df["Close"] * df["Volume"]
    df["cum_pv"] = df.groupby(day_key)["pv"].cumsum()
    df["cum_v"]  = df.groupby(day_key)["Volume"].cumsum()
    df["VWAP"]   = df["cum_pv"] / (df["cum_v"] + 1e-12)

    # Volume MA
    df["vol_ma"] = df["Volume"].rolling(vol_window).mean()

    # ATR (True Range smoothed)
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"]  - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(atr_window).mean()

    # Trading window + volume filter
    df["in_window"] = (df["ny_time"] >= trade_start_et) & (df["ny_time"] <= trade_end_et)
    df["vol_ok"] = df["Volume"] > (vol_mult * df["vol_ma"])

    # 50-EMA trend filter
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    uptrend = df["Close"] > df["EMA50"]
    downtrend = df["Close"] < df["EMA50"]

    # Signals (time + volume + trend)
    df["long_sig"]  = (df["Close"] <= df["VWAP"] * (1 - band)) & df["in_window"] & df["vol_ok"] & uptrend
    df["short_sig"] = (df["Close"] >= df["VWAP"] * (1 + band)) & df["in_window"] & df["vol_ok"] & downtrend
    return df

def position_size(atr, atr_stop_mult, risk_per_trade):
    """
    Size = floor( risk_per_trade / (ATR * atr_stop_mult) )
    - 1 unit ≈ $ move to hit stop = ATR * atr_stop_mult
    - Clamp to at least 1 if ATR > 0
    """
    if atr is None or np.isnan(atr) or atr <= 0:
        return 0
    qty = int(np.floor(risk_per_trade / (atr * atr_stop_mult)))
    return max(qty, 1)

def run_symbol(symbol):
    df = download_bars(symbol, period, interval)
    if df.empty or len(df) < 60:
        return None, None

    df = add_features(df, vol_window=vol_window, atr_window=atr_window)

    cash = initial_cash
    position = 0           # +k long, -k short, 0 flat (k = shares)
    entry_price = None
    entry_atr = None
    cooldown = 0
    trades_today = 0
    last_date = None

    # stats
    trade_list = []  # each: dict(symbol, dir, entry, exit, pnl, date)
    equity_curve = []

    # Iterate bars
    for i in range(1, len(df)):
        row = df.iloc[i]
        ts_i = df.index[i]
        cur_date = ts_i.tz_convert("America/New_York").date() if df.index.tz is not None else ts_i.tz_localize("America/New_York").date()

        # Reset daily counters
        if last_date is None or cur_date != last_date:
            trades_today = 0
        last_date = cur_date

        price = float(row["Close"])
        vwap  = float(row["VWAP"])
        atr   = float(row["ATR"]) if not np.isnan(row["ATR"]) else None

        # ====== EXIT LOGIC ======
        exit_reason = None
        if position != 0:
            # TP/SL levels set at entry ATR
            stop_dist = atr_stop_mult * entry_atr if entry_atr is not None else None
            tp_dist   = tp_mult * entry_atr if (entry_atr is not None and tp_mult > 0) else None

            # Reversion to VWAP
            if (position > 0 and price >= vwap) or (position < 0 and price <= vwap):
                exit_reason = "VWAP"
            # ATR Stop
            if stop_dist is not None and exit_reason is None:
                if position > 0 and price <= (entry_price - stop_dist):
                    exit_reason = "STOP"
                if position < 0 and price >= (entry_price + stop_dist):
                    exit_reason = "STOP"
            # Take Profit
            if tp_dist is not None and exit_reason is None:
                if position > 0 and price >= (entry_price + tp_dist):
                    exit_reason = "TP"
                if position < 0 and price <= (entry_price - tp_dist):
                    exit_reason = "TP"

        if exit_reason:
            # Close entire position
            pnl_per_share = (price - entry_price) * np.sign(position)
            gross_pnl = abs(position) * pnl_per_share
            fees = abs(position) * price * (slippage + commission)
            cash += position * price
            cash -= abs(position) * price * (slippage + commission)
            trade_list.append({
                "symbol": symbol,
                "dir": "LONG" if position > 0 else "SHORT",
                "entry": round(entry_price, 4),
                "exit": round(price, 4),
                "pnl_$": round(gross_pnl - fees, 2),
                "reason": exit_reason,
                "date": str(cur_date)
            })
            position = 0
            entry_price = None
            entry_atr = None
            cooldown = cooldown_bars
            trades_today += 1

        # ====== ENTRY LOGIC ======
        if position == 0 and cooldown == 0 and trades_today < max_trades_per_day and row["in_window"] and atr is not None:
            if row["long_sig"]:
                qty = position_size(atr, atr_stop_mult, risk_per_trade)
                if qty > 0:
                    # enter long
                    position = qty
                    entry_price = price
                    entry_atr = atr
                    cash -= qty * price
                    cash -= qty * price * (slippage + commission)

            elif row["short_sig"]:
                qty = position_size(atr, atr_stop_mult, risk_per_trade)
                if qty > 0:
                    # enter short (negative position)
                    position = -qty
                    entry_price = price
                    entry_atr = atr
                    cash += qty * price  # short sale proceeds
                    cash -= qty * price * (slippage + commission)

        if cooldown > 0:
            cooldown -= 1

        # mark-to-market equity
        equity_curve.append(cash + position * price)

    df_bt = df.iloc[1:].copy()
    if not equity_curve:
        return None, None
    df_bt["equity"] = equity_curve

    # Metrics
    rets = df_bt["equity"].pct_change().dropna()
    sharpe = (rets.mean() / (rets.std() + 1e-12)) * np.sqrt(252) if not rets.empty else 0.0
    total_return = (df_bt["equity"].iloc[-1] - initial_cash) / initial_cash * 100.0
    max_dd = ((df_bt["equity"] / df_bt["equity"].cummax()) - 1).min() * 100.0

    summary = {
        "symbol": symbol,
        "interval": interval,
        "band_%": band * 100,
        "risk_per_trade": risk_per_trade,
        "tp_mult": tp_mult,
        "return_%": round(float(total_return), 2),
        "sharpe": round(float(sharpe), 2),
        "max_dd_%": round(float(max_dd), 2),
        "trades": len(trade_list)
    }
    trades_df = pd.DataFrame(trade_list)
    return summary, trades_df

# ============ GRID SEARCH RUN ============
intervals  = ["15m","30m"]
bands      = [0.010, 0.0125, 0.015]
vol_mults  = [1.0, 1.1, 1.2]
tp_mults   = [1.0, 1.2]

all_summaries = []
all_trades = []

for interval in intervals:
    for band in bands:
        for vol_mult in vol_mults:
            for tp_mult in tp_mults:
                for sym in symbols:
                    print(f"\n=== {sym} {interval} band={band} vol={vol_mult} tp={tp_mult} ===")
                    try:
                        # temporarily override globals
                        globals()["interval"] = interval
                        globals()["band"] = band
                        globals()["vol_mult"] = vol_mult
                        globals()["tp_mult"] = tp_mult

                        summary, trades_df = run_symbol(sym)
                        if summary:
                            summary["vol_mult"] = vol_mult
                            summary["tp_mult"] = tp_mult
                            all_summaries.append(summary)
                            if trades_df is not None and not trades_df.empty:
                                trades_df["symbol"] = sym
                                trades_df["interval"] = interval
                                trades_df["band"] = band
                                trades_df["vol_mult"] = vol_mult
                                trades_df["tp_mult"] = tp_mult
                                all_trades.append(trades_df)
                        else:
                            print(f"  No trades / not enough data for {sym}.")
                    except Exception as e:
                        print(f"  Error {sym}: {e}")
                    time.sleep(sleep_between_downloads)

summ_df = pd.DataFrame(all_summaries).sort_values(by="sharpe", ascending=False)
print("\n=== Top Results ===")
print(summ_df.head(20))

# Save reports
reports_dir = os.path.join(os.path.dirname(__file__), "reports")
os.makedirs(reports_dir, exist_ok=True)
summ_path = os.path.join(reports_dir, f"vwap_enhanced2_grid_summary.csv")
summ_df.to_csv(summ_path, index=False)
print(f"\n✅ Saved summary to {summ_path}")

if all_trades:
    trades_cat = pd.concat(all_trades, ignore_index=True)
    trades_path = os.path.join(reports_dir, f"vwap_enhanced2_grid_trades.csv")
    trades_cat.to_csv(trades_path, index=False)
    print(f"✅ Saved trades to {trades_path}")
else:
    print("No individual trades to save.")
