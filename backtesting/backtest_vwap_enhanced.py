# backtesting/backtest_vwap_enhanced.py
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import time as dtime

# ---------- Tunables ----------
symbol      = "META"    # try: META, IWM
period      = "60d"
interval    = "15m"     # try 15m or 30m
band        = 0.010     # 1.0% away from VWAP to trigger
vol_mult    = 1.2       # require volume > 1.2x rolling average
vol_window  = 20        # bars for rolling volume average
atr_window  = 14        # ATR window (True Range)
atr_stop    = 0.75      # stop at 0.75 * ATR
cooldown_bars = 4       # wait after exit
max_trades_per_day = 6
initial_cash = 10000
slippage = 0.0005
commission = 0.001

# ---------- Download ----------
df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df.dropna().copy()

# ---------- Helpers ----------
# session times in US market (roughly) — skip open/close chop
ts = df.index.tz_convert("America/New_York") if df.index.tz is not None else df.index.tz_localize("America/New_York")
df["ny_time"] = ts.time
trade_start = dtime(10, 0)   # 10:00 ET
trade_end   = dtime(15, 30)  # 15:30 ET

# Daily VWAP
day_key = ts.date
df["p*v"] = df["Close"] * df["Volume"]
df["cum_pv"] = df.groupby(day_key)["p*v"].cumsum()
df["cum_v" ] = df.groupby(day_key)["Volume"].cumsum()
df["vwap"]   = df["cum_pv"] / (df["cum_v"] + 1e-12)

# Volume filter
df["vol_ma"] = df["Volume"].rolling(vol_window).mean()
df["vol_ok"] = df["Volume"] > (vol_mult * df["vol_ma"])

# ATR for stops
hl = df["High"] - df["Low"]
hc = (df["High"] - df["Close"].shift()).abs()
lc = (df["Low"]  - df["Close"].shift()).abs()
tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
df["atr"] = tr.rolling(atr_window).mean()

# Signals: only during allowed time & volume ok
df["in_window"] = (df["ny_time"] >= trade_start) & (df["ny_time"] <= trade_end)
df["long_sig"]  = (df["Close"] <= df["vwap"] * (1 - band)) & df["in_window"] & df["vol_ok"]
df["short_sig"] = (df["Close"] >= df["vwap"] * (1 + band)) & df["in_window"] & df["vol_ok"]

# ---------- Backtest ----------
cash = initial_cash
position = 0       # +1 long, -1 short, 0 flat
entry_price = None
cooldown = 0
equity_curve = []
trades_today = 0
last_day = None

for i in range(1, len(df)):
    row = df.iloc[i]
    cur_day = ts[i].date()

    # reset daily trade cap
    if last_day is None or cur_day != last_day:
        trades_today = 0
    last_day = cur_day

    price = float(row["Close"])
    vwap  = float(row["vwap"])
    atr   = float(row["atr"]) if not np.isnan(row["atr"]) else None

    # Manage existing position: exit on VWAP reversion or ATR stop
    exit_now = False
    if position != 0:
        # Reversion exit
        if (position == 1 and price >= vwap) or (position == -1 and price <= vwap):
            exit_now = True
        # ATR stop
        if atr is not None:
            if position == 1 and entry_price is not None and price <= entry_price - atr_stop * atr:
                exit_now = True
            if position == -1 and entry_price is not None and price >= entry_price + atr_stop * atr:
                exit_now = True

    if exit_now:
        cash += position * price
        cash -= abs(position) * price * (slippage + commission)
        position = 0
        entry_price = None
        cooldown = cooldown_bars
        trades_today += 1

    # Enter if flat, cooldown over, within trade cap & window
    if position == 0 and cooldown == 0 and trades_today < max_trades_per_day and row["in_window"]:
        if row["long_sig"]:
            position = 1
            entry_price = price
            cash -= position * price
            cash -= abs(position) * price * (slippage + commission)
        elif row["short_sig"]:
            position = -1
            entry_price = price
            cash -= position * price
            cash -= abs(position) * price * (slippage + commission)

    # decrement cooldown
    if cooldown > 0:
        cooldown -= 1

    equity_curve.append(cash + position * price)

df_bt = df.iloc[1:].copy()
df_bt["equity"] = equity_curve

rets = df_bt["equity"].pct_change().dropna()
sharpe = (rets.mean() / (rets.std() + 1e-12)) * np.sqrt(252) if not rets.empty else 0.0
total_return = (df_bt["equity"].iloc[-1] - initial_cash) / initial_cash * 100
max_dd = ((df_bt["equity"] / df_bt["equity"].cummax()) - 1).min() * 100

print(f"{symbol} {interval} band={band*100:.1f}%, vol>{vol_mult}x, ATR stop={atr_stop}*ATR")
print(f"Final equity: ${df_bt['equity'].iloc[-1]:.2f}")
print(f"Total return: {total_return:.2f}%")
print(f"Sharpe ratio: {sharpe:.2f}")
print(f"Max drawdown: {max_dd:.2f}%")
