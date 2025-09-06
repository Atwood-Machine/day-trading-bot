# backtesting/backtest_breakout.py
import yfinance as yf
import pandas as pd
import numpy as np
import os
import time
from datetime import time as dtime

# =================== CONFIG ===================
symbols = ["TSLA", "NVDA", "AMD", "META"]  # you can edit this
period = "60d"
interval = "15m"              # try "5m", "15m", "30m"
initial_cash = 10000.0

# ORB parameters
orb_minutes = 30              # opening range duration in minutes (e.g., 15/30/60)
break_buffer = 0.002         # 0.10% buffer above/below OR high/low to avoid noise
use_trend_filter = True       # EMA50 trend filter
ema_span = 50

# Risk & exits
risk_per_trade = 100.0        # $ risk per trade using ATR sizing
atr_window = 14
atr_stop_mult = 1.0           # stop distance = 1.0 * ATR
tp_mult = 1.5                 # take-profit = 1.5 * ATR (set 0 to disable)
use_trailing = False          # start simple; switch True later if desired
trail_mult = 1.0              # trailing distance = 1.0 * ATR

# Session & throttles
trade_start_et = dtime(10, 0)   # start taking signals
trade_end_et   = dtime(15, 30)  # stop taking new signals (exits can still happen)
cooldown_bars = 2
max_trades_per_day = 1          # conservative: 1 attempt/day; raise to 2 if good
slippage = 0.0005
commission = 0.001
sleep_between_symbols = 1.0

# Grid search toggles (set to None to run single config)
# Example grids: intervals = ["5m","15m"], orb_minutes_list=[15,30], tp_mults=[1.0,1.5]
intervals = None
orb_minutes_list = None
tp_mults = None

# =================== HELPERS ===================
def download_bars(symbol, period, interval):
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna().copy()

def with_indicators(df):
    # New York time & daily key
    ts = df.index.tz_convert("America/New_York") if df.index.tz is not None else df.index.tz_localize("America/New_York")
    df = df.copy()
    df["ny_time"] = ts.time
    df["ny_date"] = ts.date

    # ATR
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"]  - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(atr_window).mean()

    # Trend filter
    if use_trend_filter:
        df["EMA50"] = df["Close"].ewm(span=ema_span, adjust=False).mean()
    else:
        df["EMA50"] = np.nan

            # >>> NEW: volatility & volume context
    df["ATR_pct"] = (df["ATR"] / df["Close"]) * 100.0
    df["ATR_pct_ma8"] = df["ATR_pct"].rolling(8).mean()          # “consolidation” if small
    df["vol_ma20"] = df["Volume"].rolling(20).mean()
    df["vol_ok"] = df["Volume"] >= 1.2 * df["vol_ma20"]          # volume pop on the break


    return df

def position_size(atr_value):
    if atr_value is None or np.isnan(atr_value) or atr_value <= 0:
        return 0
    qty = int(np.floor(risk_per_trade / (atr_value * atr_stop_mult)))
    return max(qty, 1) if qty != np.inf else 0

def bar_minutes(df):
    idx = df.index
    if len(idx) < 2:
        return 15
    delta = (idx[1] - idx[0]).total_seconds() / 60.0
    return int(round(delta))

# Compute opening range bounds for each date (broadcast to full day)
def compute_orb(df, orb_minutes):
    df = df.copy()
    bar_min = bar_minutes(df)
    bars_needed = max(1, int(np.ceil(orb_minutes / bar_min)))

    orb_high_list = []
    orb_low_list = []

    by_day = df.groupby("ny_date", sort=False)
    for d, g in by_day:
        g2 = g.head(bars_needed)
        orb_hi = g2["High"].max()
        orb_lo = g2["Low"].min()

        hi_series = pd.Series([orb_hi] * len(g), index=g.index)
        lo_series = pd.Series([orb_lo] * len(g), index=g.index)
        orb_high_list.append(hi_series)
        orb_low_list.append(lo_series)

    df["orb_high"] = pd.concat(orb_high_list).sort_index()
    df["orb_low"] = pd.concat(orb_low_list).sort_index()
    return df

# =================== BACKTEST ===================
def run_symbol(symbol, interval, orb_minutes, tp_mult_override=None):
    df = download_bars(symbol, period, interval)
    if df.empty or len(df) < 60:
        return None, None

    df = with_indicators(df)
    df = compute_orb(df, orb_minutes)

    cash = initial_cash
    position = 0
    entry_price = None
    entry_atr = None
    highest_since_entry = None
    lowest_since_entry = None
    cooldown = 0
    trades_today = 0
    last_date = None
    long_tried_today = False
    short_tried_today = False

    trade_list = []
    equity_curve = []

    for i in range(1, len(df)):
        row = df.iloc[i]
        cur_date = row["ny_date"]

        # ===== daily reset (MUST be inside loop) =====
        if last_date is None or cur_date != last_date:
            trades_today = 0
            highest_since_entry = None
            lowest_since_entry = None
            long_tried_today = False
            short_tried_today = False
            last_date = cur_date

        price = float(row["Close"])
        atr = float(row["ATR"]) if not np.isnan(row["ATR"]) else None

        # session/time gate for *entries* (exits can happen anytime)
        in_window = (row["ny_time"] >= trade_start_et) and (row["ny_time"] <= trade_end_et)

        # ===== exits =====
        exit_reason = None
        if position != 0:
            # trailing stop
            if use_trailing and entry_atr is not None:
                if position > 0:
                    highest_since_entry = price if highest_since_entry is None else max(highest_since_entry, price)
                    trail_stop = highest_since_entry - trail_mult * entry_atr
                    if price <= trail_stop:
                        exit_reason = "TRAIL"
                else:
                    lowest_since_entry = price if lowest_since_entry is None else min(lowest_since_entry, price)
                    trail_stop = lowest_since_entry + trail_mult * entry_atr
                    if price >= trail_stop:
                        exit_reason = "TRAIL"

            # ATR stop
            if exit_reason is None and entry_atr is not None:
                stop_dist = atr_stop_mult * entry_atr
                if position > 0 and price <= (entry_price - stop_dist):
                    exit_reason = "STOP"
                if position < 0 and price >= (entry_price + stop_dist):
                    exit_reason = "STOP"

            # Take profit
            use_tp = tp_mult_override if tp_mult_override is not None else tp_mult
            if exit_reason is None and use_tp > 0 and entry_atr is not None:
                tp_dist = use_tp * entry_atr
                if position > 0 and price >= (entry_price + tp_dist):
                    exit_reason = "TP"
                if position < 0 and price <= (entry_price - tp_dist):
                    exit_reason = "TP"

        if exit_reason:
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
            highest_since_entry = None
            lowest_since_entry = None
            cooldown = cooldown_bars
            trades_today += 1

        # ===== entries =====
        if position == 0 and cooldown == 0 and trades_today < max_trades_per_day and in_window and atr is not None:
            # trend filter
            trend_ok_long = True
            trend_ok_short = True
            if use_trend_filter:
                ema_val = float(row["EMA50"]) if not np.isnan(row["EMA50"]) else None
                if ema_val is None:
                    trend_ok_long = trend_ok_short = False
                else:
                    trend_ok_long = price > ema_val
                    trend_ok_short = price < ema_val

            # Opening range levels
            orb_hi = float(row["orb_high"])
            orb_lo = float(row["orb_low"])

            # >>> NEW: true cross using High/Low of the bar vs buffer-adjusted levels
            prev_high = float(df.iloc[i-1]["High"])
            prev_low  = float(df.iloc[i-1]["Low"])
            hi_lvl = orb_hi * (1 + break_buffer)
            lo_lvl = orb_lo * (1 - break_buffer)

            long_break  = (prev_high < hi_lvl) and (float(row["High"]) >= hi_lvl)
            short_break = (prev_low  > lo_lvl) and (float(row["Low"])  <= lo_lvl)

            # >>> NEW: require consolidation before the break (low ATR%)
            consolidating = bool(row["ATR_pct_ma8"] <= 0.60)   # try 0.60%, tune 0.4–0.8

            # >>> NEW: require volume pop
            vol_ok = bool(row["vol_ok"])

            # daily attempt caps (avoid multiple tries after fake-out)
            # If you want one attempt TOTAL per day:
            if long_tried_today or short_tried_today:
                long_break = False
                short_break = False

            # (If you prefer one per direction per day, comment above block and use:)
            # if long_tried_today:  long_break = False
            # if short_tried_today: short_break = False

            qty = position_size(atr)
            if qty > 0 and consolidating and vol_ok:
                if long_break and trend_ok_long and not long_tried_today:
                    position = qty
                    entry_price = price
                    entry_atr = atr
                    highest_since_entry = price
                    cash -= qty * price
                    cash -= qty * price * (slippage + commission)
                    long_tried_today = True
                elif short_break and trend_ok_short and not short_tried_today:
                    position = -qty
                    entry_price = price
                    entry_atr = atr
                    lowest_since_entry = price
                    cash += qty * price
                    cash -= qty * price * (slippage + commission)
                    short_tried_today = True


            # breakout signals versus opening range
            orb_hi = float(row["orb_high"])
            orb_lo = float(row["orb_low"])

            # require a TRUE cross this bar (prior close on the other side)
            prev_close = float(df.iloc[i-1]["Close"])
            long_break = (prev_close < orb_hi * (1 + break_buffer)) and (price >= orb_hi * (1 + break_buffer))
            short_break = (prev_close > orb_lo * (1 - break_buffer)) and (price <= orb_lo * (1 - break_buffer))

            # daily attempt caps (avoid multiple tries after a fake-out)
            if long_tried_today and short_tried_today:
                long_break = False
                short_break = False
            elif long_tried_today:
                long_break = False
            elif short_tried_today:
                short_break = False

            qty = position_size(atr)
            if qty > 0:
                if long_break and trend_ok_long and not long_tried_today:
                    position = qty
                    entry_price = price
                    entry_atr = atr
                    highest_since_entry = price
                    cash -= qty * price
                    cash -= qty * price * (slippage + commission)
                    long_tried_today = True
                elif short_break and trend_ok_short and not short_tried_today:
                    position = -qty
                    entry_price = price
                    entry_atr = atr
                    lowest_since_entry = price
                    cash += qty * price
                    cash -= qty * price * (slippage + commission)
                    short_tried_today = True

        if cooldown > 0:
            cooldown -= 1

        # mark-to-market equity
        equity_curve.append(cash + position * price)

    df_bt = df.iloc[1:].copy()
    if not equity_curve:
        return None, None
    df_bt["equity"] = equity_curve

    # metrics
    rets = df_bt["equity"].pct_change().dropna()
    sharpe = (rets.mean() / (rets.std() + 1e-12)) * np.sqrt(252) if not rets.empty else 0.0
    total_return = (df_bt["equity"].iloc[-1] - initial_cash) / initial_cash * 100.0
    max_dd = ((df_bt["equity"] / df_bt["equity"].cummax()) - 1).min() * 100.0

    summary = {
        "symbol": symbol,
        "interval": interval,
        "orb_min": orb_minutes,
        "break_buffer_%": break_buffer * 100,
        "risk_per_trade": risk_per_trade,
        "atr_stop": atr_stop_mult,
        "tp_mult": tp_mult if tp_mult_override is None else tp_mult_override,
        "trail_mult": trail_mult if use_trailing else 0.0,
        "use_trend": use_trend_filter,
        "return_%": round(float(total_return), 2),
        "sharpe": round(float(sharpe), 2),
        "max_dd_%": round(float(max_dd), 2),
        "trades": len(trade_list),
    }
    trades_df = pd.DataFrame(trade_list) if trade_list else pd.DataFrame()
    return summary, trades_df

# =================== RUN ===================
def single_run():
    summaries = []
    trades_all = []
    for sym in symbols:
        print(f"\n=== ORB {sym} ({interval}) OR={orb_minutes}m ===")
        try:
            summary, trades_df = run_symbol(sym, interval, orb_minutes)
            if summary:
                summaries.append(summary)
            if trades_df is not None and not trades_df.empty:
                trades_df["symbol"] = sym
                trades_df["interval"] = interval
                trades_df["orb_min"] = orb_minutes
                trades_all.append(trades_df)
        except Exception as e:
            print(f"  Error {sym}: {e}")
        time.sleep(sleep_between_symbols)

    summ_df = pd.DataFrame(summaries).sort_values(by="sharpe", ascending=False)
    print("\n=== ORB Summary (single config) ===")
    print(summ_df)

    # Save
    reports = os.path.join(os.path.dirname(__file__), "reports")
    os.makedirs(reports, exist_ok=True)
    summ_path = os.path.join(reports, f"orb_summary_{interval}_{orb_minutes}m.csv")
    summ_df.to_csv(summ_path, index=False)
    print(f"\n✅ Saved summary to {summ_path}")

    if trades_all:
        trades_cat = pd.concat(trades_all, ignore_index=True)
        trades_path = os.path.join(reports, f"orb_trades_{interval}_{orb_minutes}m.csv")
        trades_cat.to_csv(trades_path, index=False)
        print(f"✅ Saved trades to {trades_path}")

def grid_run():
    intervals_g  = intervals or [interval]
    orb_list_g   = orb_minutes_list or [orb_minutes]
    tp_mults_g   = tp_mults or [tp_mult]

    all_summ = []
    all_trades = []

    for iv in intervals_g:
        for orb_m in orb_list_g:
            for tp_m in tp_mults_g:
                for sym in symbols:
                    print(f"\n=== ORB {sym} ({iv}) OR={orb_m}m TP={tp_m} ===")
                    try:
                        summary, trades_df = run_symbol(sym, iv, orb_m, tp_mult_override=tp_m)
                        if summary:
                            summary["interval"] = iv
                            summary["orb_min"] = orb_m
                            summary["tp_mult"] = tp_m
                            all_summ.append(summary)
                        if trades_df is not None and not trades_df.empty:
                            trades_df["symbol"] = sym
                            trades_df["interval"] = iv
                            trades_df["orb_min"] = orb_m
                            trades_df["tp_mult"] = tp_m
                            all_trades.append(trades_df)
                    except Exception as e:
                        print(f"  Error {sym}: {e}")
                    time.sleep(sleep_between_symbols)

    df_s = pd.DataFrame(all_summ).sort_values(by="sharpe", ascending=False)
    print("\n=== ORB Grid Top 20 ===")
    print(df_s.head(20))

    reports = os.path.join(os.path.dirname(__file__), "reports")
    os.makedirs(reports, exist_ok=True)
    s_path = os.path.join(reports, "orb_grid_summary.csv")
    df_s.to_csv(s_path, index=False)
    print(f"\n✅ Saved grid summary to {s_path}")

    if all_trades:
        t_path = os.path.join(reports, "orb_grid_trades.csv")
        pd.concat(all_trades, ignore_index=True).to_csv(t_path, index=False)
        print(f"✅ Saved grid trades to {t_path}")

if __name__ == "__main__":
    if any(x is not None for x in [intervals, orb_minutes_list, tp_mults]):
        grid_run()
    else:
        single_run()
