# backtest.py
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Parameters ---
symbol = "SPY"
start_date = "2022-01-01"
end_date = "2023-12-31"
sma_fast = 20
sma_slow = 60
rsi_period = 14
initial_cash = 10000
slippage = 0.0005  # 0.05%
commission = 0.001  # 0.1%

# --- Download data ---
df = yf.download(symbol, start=start_date, end=end_date, interval="1d")

# Flatten columns if yfinance adds ticker as extra level
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df.dropna(inplace=True)

# --- Indicators ---
df["sma_fast"] = df["Close"].rolling(sma_fast).mean()
df["sma_slow"] = df["Close"].rolling(sma_slow).mean()

delta = df["Close"].diff()
gain = (delta.where(delta > 0, 0)).rolling(rsi_period).mean()
loss = (-delta.where(delta < 0, 0)).rolling(rsi_period).mean()
rs = gain / loss
df["rsi"] = 100 - (100 / (1 + rs))

# --- Strategy rules ---
df["signal"] = 0
df.loc[(df["sma_fast"] > df["sma_slow"]) & (df["rsi"] > 55), "signal"] = 1  # long
df.loc[(df["sma_fast"] < df["sma_slow"]) & (df["rsi"] < 45), "signal"] = -1 # short

# --- Backtest loop ---
cash = initial_cash
position = 0
equity_curve = []

for i in range(1, len(df)):
    price = df["Close"].iloc[i]
    signal = df["signal"].iloc[i]
    
    # close existing position if signal changes
    if position != 0 and signal != position:
        cash += position * price
        cash -= abs(position) * price * (slippage + commission)
        position = 0
    
    # open new position
    if position == 0 and signal != 0:
        position = signal
        cash -= position * price
        cash -= abs(position) * price * (slippage + commission)
    
    # mark-to-market
    equity = cash + position * price
    equity_curve.append(equity)

df = df.iloc[1:]
df["equity"] = equity_curve

# --- Results ---
returns = df["equity"].pct_change().dropna()
if returns.std() == 0 or returns.empty:
    sharpe = 0.0
else:
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252)

total_return = (df["equity"].iloc[-1] - initial_cash) / initial_cash * 100
max_dd = ((df["equity"] / df["equity"].cummax()) - 1).min() * 100

print(f"Final equity: ${df['equity'].iloc[-1]:.2f}")
print(f"Total return: {total_return:.2f}%")
print(f"Sharpe ratio: {sharpe:.2f}")
print(f"Max drawdown: {max_dd:.2f}%")

# --- Plot ---
plt.figure(figsize=(10,6))
plt.plot(df.index, df["equity"], label="Equity Curve")
plt.title(f"Backtest {symbol} {start_date}–{end_date}")
plt.xlabel("Date")
plt.ylabel("Equity ($)")
plt.legend()
plt.show()
