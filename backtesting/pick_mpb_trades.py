# backtesting/pick_mpb_trades.py
import os
import pandas as pd

REPORTS = "/Users/atwoodmeyberg/Desktop/alpaca_trader_bot/backtesting/reports"

filtered_path = os.path.join(REPORTS, "mpb_grid_filtered.csv")
trades_path   = os.path.join(REPORTS, "mpb_grid_trades.csv")

print("Loading filtered:", filtered_path)
print("Loading trades:  ", trades_path)

df_f = pd.read_csv(filtered_path)
df_t = pd.read_csv(trades_path)

# Sanity check
need_cols = {"symbol", "interval", "tp_mult"}
if not need_cols.issubset(df_f.columns):
    raise ValueError(f"Filtered file missing columns {need_cols - set(df_f.columns)}")
if not need_cols.issubset(df_t.columns):
    raise ValueError(f"Trades file missing columns {need_cols - set(df_t.columns)}")

# Match only configs present in filtered
keys = df_f[["symbol", "interval", "tp_mult"]].drop_duplicates()
merged = df_t.merge(keys, on=["symbol", "interval", "tp_mult"], how="inner")

out_path = os.path.join(REPORTS, "mpb_grid_trades_TOP.csv")
merged.to_csv(out_path, index=False)

print(f"\n✅ Saved top trades to {out_path}")
print(f"Rows: {len(merged)}  Unique configs: {keys.shape[0]}")
