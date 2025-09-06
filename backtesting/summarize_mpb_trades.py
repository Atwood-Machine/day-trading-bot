import os
import pandas as pd

REPORTS = "/Users/atwoodmeyberg/Desktop/alpaca_trader_bot/backtesting/reports"
trades_path = os.path.join(REPORTS, "mpb_grid_trades_TOP.csv")

df = pd.read_csv(trades_path)

# Ensure pnl_$ is numeric
df["pnl_$"] = pd.to_numeric(df["pnl_$"], errors="coerce")

# Group by config
group_cols = ["symbol","interval","tp_mult"]
summary = []

for cfg, grp in df.groupby(group_cols):
    trades = len(grp)
    wins = grp[grp["pnl_$"] > 0]
    losses = grp[grp["pnl_$"] < 0]

    total_pnl = grp["pnl_$"].sum()
    win_rate = len(wins) / trades * 100 if trades else 0
    avg_win = wins["pnl_$"].mean() if not wins.empty else 0
    avg_loss = losses["pnl_$"].mean() if not losses.empty else 0
    gross_win = wins["pnl_$"].sum()
    gross_loss = abs(losses["pnl_$"].sum())
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

    summary.append({
        "symbol": cfg[0],
        "interval": cfg[1],
        "tp_mult": cfg[2],
        "trades": trades,
        "win_rate_%": round(win_rate,2),
        "avg_win": round(avg_win,2),
        "avg_loss": round(avg_loss,2),
        "profit_factor": round(profit_factor,2),
        "total_pnl": round(total_pnl,2),
    })

df_summary = pd.DataFrame(summary).sort_values("profit_factor", ascending=False)

print("\n=== MPB Trades Summary ===")
print(df_summary)

out_path = os.path.join(REPORTS, "mpb_grid_trades_TOP_summary.csv")
df_summary.to_csv(out_path, index=False)
print(f"\n✅ Saved summary to {out_path}")
