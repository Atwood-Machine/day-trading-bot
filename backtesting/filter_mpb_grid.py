# backtesting/filter_mpb_grid.py
import os, time
import pandas as pd

# --- Explicit MPB summary path ---
SUMMARY_PATH = "/Users/atwoodmeyberg/Desktop/alpaca_trader_bot/backtesting/reports/mpb_grid_summary.csv"
print("Loading:", SUMMARY_PATH)

df = pd.read_csv(SUMMARY_PATH)

# MPB columns expected: symbol, interval, ema_fast, ema_slow, pullback_%, vol_pop_mult,
# risk_per_trade, atr_stop, tp_mult, return_%, sharpe, max_dd_%

required = {"symbol","interval","return_%","sharpe","max_dd_%"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns {missing}. Available: {list(df.columns)}")

# ---- Filters (tune as you like) ----
MIN_SHARPE = 0.35
MAX_DD     = -8.0     # drawdown must be better than -8%
MIN_RETURN = 4.0      # at least +4% over the backtest window

mask = (df["sharpe"] >= MIN_SHARPE) & (df["max_dd_%"] >= MAX_DD) & (df["return_%"] >= MIN_RETURN)
filtered = df[mask].copy()

# Add a simple efficiency score to rank
filtered["efficiency"] = filtered["return_%"] / (filtered["max_dd_%"].abs() + 1e-9)
filtered = filtered.sort_values(["sharpe","efficiency","return_%"], ascending=[False,False,False])

print("\n=== MPB Filtered (top 20) ===")
print(filtered.head(20))

# Save to reports + Desktop (timestamped)
reports_dir = os.path.dirname(SUMMARY_PATH)
base_name   = os.path.basename(SUMMARY_PATH).replace("_summary", "_filtered")
out_reports = os.path.join(reports_dir, base_name)

ts = time.strftime("%Y%m%d-%H%M%S")
out_desktop = f"/Users/atwoodmeyberg/Desktop/{base_name.replace('.csv', f'_{ts}.csv')}"

os.makedirs(reports_dir, exist_ok=True)
filtered.to_csv(out_reports, index=False)
filtered.to_csv(out_desktop, index=False)

print(f"\n✅ Saved filtered results to:\n  1) {out_reports}\n  2) {out_desktop}")
print(f"Exists? reports copy={os.path.exists(out_reports)}, desktop copy={os.path.exists(out_desktop)}")
