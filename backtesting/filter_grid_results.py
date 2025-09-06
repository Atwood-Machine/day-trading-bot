# backtesting/filter_grid_results.py
import pandas as pd
import os
import pandas as pd, os, time

# ✅ Force MPB grid summary
summary_path = "/Users/atwoodmeyberg/Desktop/alpaca_trader_bot/backtesting/reports/mpb_grid_summary.csv"

print(f"Loading: {summary_path}")
df = pd.read_csv(summary_path)

# Path to your saved grid summary (adjust if it's in reports/)
summary_path = os.path.join(
    os.path.dirname(__file__),
    "reports",
    "vwap_enhanced2_grid_summary.csv"
)

print(f"Loading: {summary_path}")
df = pd.read_csv(summary_path)

# Apply filters
filtered = df[
    (df["trades"] >= 20) &        # at least 20 trades
    (df["sharpe"] >= 0.5) &       # decent edge
    (df["max_dd_%"] > -5)         # avoid big blowups
]

# Sort by Sharpe
filtered = filtered.sort_values(by="sharpe", ascending=False)

print("\n=== Filtered Top Results ===")
print(filtered.head(20))

import os, time

# ... (everything above unchanged)

# Save next to the reports dir AND to Desktop with a timestamp
base_name = os.path.basename(summary_path).replace("_summary", "_filtered")
reports_dir = os.path.dirname(summary_path)
out_path = os.path.join(reports_dir, base_name)

# Also save a copy to Desktop with timestamp
ts = time.strftime("%Y%m%d-%H%M%S")
desktop_copy = f"/Users/atwoodmeyberg/Desktop/{base_name.replace('.csv', f'_{ts}.csv')}"

# ensure directory exists
os.makedirs(reports_dir, exist_ok=True)

filtered.to_csv(out_path, index=False)
filtered.to_csv(desktop_copy, index=False)

print(f"\n✅ Saved filtered results to:\n  1) {out_path}\n  2) {desktop_copy}")
print(f"Exists? reports copy={os.path.exists(out_path)}, desktop copy={os.path.exists(desktop_copy)}")
