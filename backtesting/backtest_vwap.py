import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Parameters ---
symbol = "SPY"
period = "60d"
interval = "15m"
initial_cash = 10000
threshold = 0.002  # 0.2% away from VWAP
slippage = 0.0005
commission = 0.001

# --- Download intraday data ---
df = yf.download(symbol, period=period, interval=interval)

# Flatten columns if yfinance adds ticker as extra level
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df.dropna(inplace=True)

# VWAP
df["vwap"] = (df["Close"] * df["Volume"]).cumsum() / df["Volume"].cumsum()

# --- Strategy rules ---
df["signal"] = 0
df.loc[df["Close"] < df["vwap"] * (1 - threshold), "signal"] = 1   # Long
df.loc[df["Close"] > df["vwap"] * (1 + threshold), "signal"] = -1  # Short

# --- Backtest ---
cash = initial_cash
position = 0
equity_curve = []

for i in range(1, len(df)):
    price = df["Close"].iloc[i]
    signal = df["signal"].iloc[i]

    # Close position if price reverts to VWAP
    if position != 0 and ((position == 1 and price >= df["vwap"].iloc[i]) or
                          (position == -1 and price <= df["vwap"].iloc[i])):
        cash += position * price
        cash -= abs(position) * price * (slippage + commission)
        position = 0

    # Open new position
    if position == 0 and signal != 0:
        position = signal
        cash -= position * price
        cash -= abs(position) * price * (slippage + commission)

    # Mark-to-market
    equity = cash + position * price
    equity_curve.append(equity)

df = df.iloc[1:]
df["equity"] = equity_curve

# --- Results ---
returns = df["equity"].pct_change().dropna()
sharpe = (returns.mean() / returns.std() * np.sqrt(252)) if not returns.empty else 0
total_return = (df["equity"].iloc[-1] - initial_cash) / initial_cash * 100
max_dd = ((df["equity"] / df["equity"].cummax()) - 1).min() * 100

print(f"Final equity: ${df['equity'].iloc[-1]:.2f}")
print(f"Total return: {total_return:.2f}%")
print(f"Sharpe ratio: {sharpe:.2f}")
print(f"Max drawdown: {max_dd:.2f}%")

# --- Plot ---
plt.figure(figsize=(10,6))
plt.plot(df.index, df["equity"], label="Equity Curve")
plt.title(f"VWAP Mean Reversion Backtest {symbol} ({interval})")
plt.xlabel("Date")
plt.ylabel("Equity ($)")
plt.legend()
plt.show()
