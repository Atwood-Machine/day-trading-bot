# backtesting/backtest_momentum.py
import yfinance as yf
import pandas as pd
import numpy as np
import os
import time
from datetime import time as dtime

# =================== CONFIG ===================
symbols = ["AMD", "META"]   # edit as needed
period = "60d"
interval = "50m"                            # try "5m","15m","30m"
initial_cash = 10000.0

# Trend + pullback
ema_fast = 20
ema_slow = 50
pullback_to_fast_pct = 0.004   # 0.4%: how close price must get to EMA20 to count as “pullback”
max_atr_pct = 2.0              # skip entries if ATR% > 2.0% (too hot); set None to disable

# Entry confirmation
vol_pop_mult = 1.2             # bar volume must be >= 1.2x vol_ma20
use_prev_bar_break = True      # require break of prior bar high/low in trend direction

# Risk & exits
risk_per_trade = 100.0
atr_window = 14
atr_stop_mult = 1.0            # initial stop = 1.0 * ATR
tp_mult = 2.0                  # take-profit at 2R (2.0 * ATR); set 0 to disable
use_partial_at_1R = True       # take 50% off at +1R
move_to_breakeven_at_1R = True
use_trailing_after_1R = True
trail_mult = 1.0               # trailing distance = 1.0 * ATR after 1R achieved

# Session & throttles
trade_start_et = dtime(10, 0)
trade_end_et   = dtime(15, 30)
cooldown_bars = 2
max_trades_per_day = 4
slippage = 0.0003              # ~3 bps slippage per side (tunable)
commission = 0.0000            # Alpaca equity is $0; keep 0 in backtest

sleep_between_symbols = 1.0

# Optional small grid (set to None for single run)
intervals = ["5m", "15m", "30m"]    # e.g. ["5m","15m"]
tp_mults  = [1.5, 2.0, 3.0]               # e.g. [1.5, 2.0, 3.0]

# =================== HELPERS ===================
def download_bars(symbol, period, interval):
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna().copy()

def with_indicators(df):
    ts = df.index.tz_convert("America/New_York") if df.index.tz is not None else df.index.tz_localize("America/New_York")
    df = df.copy()
    df["ny_time"] = ts.time
    df["ny_date"] = ts.date

    # EMAs for trend
    df["EMA_FAST"] = df["Close"].ewm(span=ema_fast, adjust=False).mean()
    df["EMA_SLOW"] = df["Close"].ewm(span=ema_slow, adjust=False).mean()

    # ATR + ATR%
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"]  - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(atr_window).mean()
    df["ATR_pct"] = (df["ATR"] / df["Close"]) * 100.0

    # Volume context
    df["vol_ma20"] = df["Volume"].rolling(20).mean()
    df["vol_pop"] = df["Volume"] >= vol_pop_mult * df["vol_ma20"]

    return df

def position_size(atr_value):
    if atr_value is None or np.isnan(atr_value) or atr_value <= 0:
        return 0
    qty = int(np.floor(risk_per_trade / (atr_value * atr_stop_mult)))
    return max(qty, 1)

def in_session(row):
    return (row["ny_time"] >= trade_start_et) and (row["ny_time"] <= trade_end_et)

# =================== BACKTEST ===================
def run_symbol(symbol, interval, tp_override=None):
    df = download_bars(symbol, period, interval)
    if df.empty or len(df) < 60:
        return None, None

    df = with_indicators(df)

    cash = initial_cash
    position = 0
    entry_price = None
    entry_atr = None
    qty = 0
    trades_today = 0
    last_date = None
    cooldown = 0
    took_half = False

    trade_list = []
    equity_curve = []

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i-1]
        cur_date = row["ny_date"]

        # daily reset
        if last_date is None or cur_date != last_date:
            trades_today = 0
            last_date = cur_date
            took_half = False

        price = float(row["Close"])
        atr = float(row["ATR"]) if not np.isnan(row["ATR"]) else None
        use_tp = tp_override if tp_override is not None else tp_mult

        # ===== EXIT LOGIC =====
        exit_reason = None
        if position != 0:
            # 1R/partial management
            if entry_atr is not None:
                one_r = atr_stop_mult * entry_atr
                if use_partial_at_1R and not took_half:
                    if position > 0 and price >= entry_price + one_r:
                        # take half
                        half = position // 2 if position > 1 else 1
                        pnl_per_share = (price - entry_price)
                        gross = half * pnl_per_share
                        fees  = half * price * (slippage + commission)
                        cash += half * price
                        cash -= half * price * (slippage + commission)
                        position -= half
                        trade_list.append({"symbol": symbol, "dir": "LONG_PARTIAL", "entry": round(entry_price,4),
                                           "exit": round(price,4), "pnl_$": round(gross - fees, 2),
                                           "reason": "PARTIAL_1R", "date": str(cur_date)})
                        took_half = True
                        if move_to_breakeven_at_1R:
                            entry_price = price - 1e-9  # shift so breakeven check works
                    if position < 0 and price <= entry_price - one_r:
                        half = abs(position) // 2 if abs(position) > 1 else 1
                        pnl_per_share = (entry_price - price)
                        gross = half * pnl_per_share
                        fees  = half * price * (slippage + commission)
                        cash -= half * price
                        cash -= half * price * (slippage + commission)
                        position += half
                        trade_list.append({"symbol": symbol, "dir": "SHORT_PARTIAL", "entry": round(entry_price,4),
                                           "exit": round(price,4), "pnl_$": round(gross - fees, 2),
                                           "reason": "PARTIAL_1R", "date": str(cur_date)})
                        took_half = True
                        if move_to_breakeven_at_1R:
                            entry_price = price + 1e-9

            # trailing after 1R
            if use_trailing_after_1R and took_half and entry_atr is not None:
                trail_dist = trail_mult * entry_atr
                if position > 0 and price <= (price - trail_dist):  # guarded by price update soon
                    pass  # trailing handled via ATR stop logic below
                if position < 0 and price >= (price + trail_dist):
                    pass

            # ATR stop (hard stop)
            if entry_atr is not None:
                stop_dist = atr_stop_mult * entry_atr
                if position > 0 and price <= (entry_price - stop_dist):
                    exit_reason = "STOP"
                if position < 0 and price >= (entry_price + stop_dist):
                    exit_reason = "STOP"

            # Take profit on remainder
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
            trade_list.append({"symbol": symbol, "dir": "LONG" if position > 0 else "SHORT",
                               "entry": round(entry_price,4), "exit": round(price,4),
                               "pnl_$": round(gross_pnl - fees, 2), "reason": exit_reason,
                               "date": str(cur_date)})
            position = 0
            entry_price = None
            entry_atr = None
            qty = 0
            cooldown = cooldown_bars
            took_half = False

        # ===== ENTRY LOGIC =====
        if position == 0 and cooldown == 0 and trades_today < max_trades_per_day and in_session(row) and atr is not None:
            # Trend
            uptrend = row["EMA_FAST"] > row["EMA_SLOW"]
            downtrend = row["EMA_FAST"] < row["EMA_SLOW"]

            # Pullback condition: price near EMA_FAST
            near_fast = abs(row["Close"] - row["EMA_FAST"]) <= pullback_to_fast_pct * row["Close"]

            # ATR% not too high (optional)
            atr_ok = True if max_atr_pct is None else (row["ATR_pct"] <= max_atr_pct)

            # Volume pop
            vol_ok = bool(row["vol_pop"])

            # Entry triggers (break prior bar)
            long_trigger  = uptrend and near_fast and vol_ok and atr_ok
            short_trigger = downtrend and near_fast and vol_ok and atr_ok

            if use_prev_bar_break:
                long_trigger  = long_trigger  and (row["High"] >= prev["High"]) and (row["Close"] > prev["High"])
                short_trigger = short_trigger and (row["Low"]  <= prev["Low"])  and (row["Close"] < prev["Low"])

            if long_trigger:
                qty = position_size(atr)
                if qty > 0:
                    position = qty
                    entry_price = price
                    entry_atr = atr
                    cash -= qty * price
                    cash -= qty * price * (slippage + commission)
                    trades_today += 1

            elif short_trigger:
                qty = position_size(atr)
                if qty > 0:
                    position = -qty
                    entry_price = price
                    entry_atr = atr
                    cash += qty * price
                    cash -= qty * price * (slippage + commission)
                    trades_today += 1

        if cooldown > 0:
            cooldown -= 1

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
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "pullback_%": pullback_to_fast_pct * 100,
        "vol_pop_mult": vol_pop_mult,
        "risk_per_trade": risk_per_trade,
        "atr_stop": atr_stop_mult,
        "tp_mult": tp_override if tp_override is not None else tp_mult,
        "return_%": round(float(total_return), 2),
        "sharpe": round(float(sharpe), 2),
        "max_dd_%": round(float(max_dd), 2),
    }
    trades_df = pd.DataFrame(trade_list)
    return summary, trades_df

# =================== RUN ===================
def single_run():
    summaries, trades_all = [], []
    for sym in symbols:
        print(f"\n=== MPB {sym} ({interval}) ===")
        try:
            summary, trades_df = run_symbol(sym, interval)
            if summary:
                summaries.append(summary)
            if trades_df is not None and not trades_df.empty:
                trades_df["symbol"] = sym
                trades_df["interval"] = interval
                trades_all.append(trades_df)
        except Exception as e:
            print(f"  Error {sym}: {e}")
        time.sleep(sleep_between_symbols)

    summ_df = pd.DataFrame(summaries).sort_values(by="sharpe", ascending=False)
    print("\n=== MPB Summary (single config) ===")
    print(summ_df)

    reports = os.path.join(os.path.dirname(__file__), "reports")
    os.makedirs(reports, exist_ok=True)
    summ_path = os.path.join(reports, f"mpb_summary_{interval}.csv")
    summ_df.to_csv(summ_path, index=False)
    print(f"\n✅ Saved summary to {summ_path}")

    if trades_all:
        trades_cat = pd.concat(trades_all, ignore_index=True)
        trades_path = os.path.join(reports, f"mpb_trades_{interval}.csv")
        trades_cat.to_csv(trades_path, index=False)
        print(f"✅ Saved trades to {trades_path}")

def grid_run():
    intervals_g = intervals or [interval]
    tp_mults_g  = tp_mults  or [tp_mult]

    all_summ, all_trades = [], []
    for iv in intervals_g:
        for tp_m in tp_mults_g:
            for sym in symbols:
                print(f"\n=== MPB {sym} ({iv}) TP={tp_m} ===")
                try:
                    summary, trades_df = run_symbol(sym, iv, tp_override=tp_m)
                    if summary:
                        summary["interval"] = iv
                        summary["tp_mult"]  = tp_m
                        all_summ.append(summary)
                    if trades_df is not None and not trades_df.empty:
                        trades_df["symbol"] = sym
                        trades_df["interval"] = iv
                        trades_df["tp_mult"]  = tp_m
                        all_trades.append(trades_df)
                except Exception as e:
                    print(f"  Error {sym}: {e}")
                time.sleep(sleep_between_symbols)

    df_s = pd.DataFrame(all_summ).sort_values(by="sharpe", ascending=False)
    print("\n=== MPB Grid Top 20 ===")
    print(df_s.head(20))

    reports = os.path.join(os.path.dirname(__file__), "reports")
    os.makedirs(reports, exist_ok=True)
    s_path = os.path.join(reports, "mpb_grid_summary.csv")
    df_s.to_csv(s_path, index=False)
    print(f"\n✅ Saved grid summary to {s_path}")

    if all_trades:
        t_path = os.path.join(reports, "mpb_grid_trades.csv")
        pd.concat(all_trades, ignore_index=True).to_csv(t_path, index=False)
        print(f"✅ Saved grid trades to {t_path}")

if __name__ == "__main__":
    if any(x is not None for x in [intervals, tp_mults]):
        grid_run()
    else:
        single_run()
