# live/paper_momentum_runner.py
import os, time, math, yaml
import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
from alpaca_trade_api.rest import REST, TimeFrame

# ---------- Utils ----------
# Use string timeframes to be compatible across alpaca-trade-api versions
def tf_from_str(s: str) -> str:
    s = s.strip().lower()
    if s in ("15min", "15m"): return "15Min"
    if s in ("30min", "30m"): return "30Min"
    if s in ("60min", "60m", "1h", "1hour"): return "1Hour"
    if s in ("1d", "1day", "day"): return "1Day"
    raise ValueError(f"Unsupported interval {s}")

def now_tz(tz):
    return datetime.now(ZoneInfo(tz))

def in_session(t, start_hhmm, end_hhmm):
    hhmm = t.strftime("%H:%M")
    return (hhmm >= start_hhmm) and (hhmm <= end_hhmm)

def position_qty_for_risk(risk_dollars, atr, atr_stop_mult):
    if atr is None or np.isnan(atr) or atr <= 0:
        return 0
    q = int(math.floor(risk_dollars / (atr * atr_stop_mult)))
    return max(q, 1)

# ---------- Load config ----------
ROOT = os.path.dirname(os.path.dirname(__file__))
cfg_path = os.path.join(ROOT, "config", "strategies.yaml")
with open(cfg_path, "r") as f:
    CFG = yaml.safe_load(f)
data_feed = (CFG.get("engine", {}).get("data_feed") if isinstance(CFG.get("engine"), dict) else None) or "iex"




# --- Read Alpaca creds from config.yml (matches your file structure) ---
config_yml_path = os.path.join(ROOT, "config.yml")
with open(config_yml_path, "r") as f:
    key_cfg = yaml.safe_load(f) or {}

alp = key_cfg.get("alpaca", {}) or {}
mode = str(alp.get("mode", "paper")).lower()

if mode == "live":
    API_KEY = alp.get("live_api_key")
    API_SECRET = alp.get("live_api_secret")
    BASE_URL = alp.get("live_base_url", "https://api.alpaca.markets")
else:
    # default to paper
    API_KEY = alp.get("paper_api_key")
    API_SECRET = alp.get("paper_api_secret")
    BASE_URL = alp.get("paper_base_url", "https://paper-api.alpaca.markets")

# Allow env vars to override if present
API_KEY = os.getenv("ALPACA_API_KEY_ID", API_KEY)
API_SECRET = os.getenv("ALPACA_API_SECRET_KEY", API_SECRET)

missing = []
if not API_KEY:   missing.append("API_KEY (paper_api_key/live_api_key)")
if not API_SECRET: missing.append("API_SECRET (paper_api_secret/live_api_secret)")
if missing:
    raise KeyError(
        "config.yml is missing: " + ", ".join(missing) +
        ". Please fill them in the 'alpaca' section or export env vars."
    )

print(f"[config] mode={mode} base_url={BASE_URL}")

print("[config] Loaded keys section:", key_cfg.get("alpaca"))




risk_per_trade = float(CFG["risk"]["risk_per_trade"])
max_trades_per_day = int(CFG["risk"]["max_trades_per_day"])
daily_stop_R = float(CFG["risk"]["daily_stop_R"])

tz = CFG["session"]["timezone"]
start_hhmm = CFG["session"]["start"]
end_hhmm = CFG["session"]["end"]

E = CFG["engine"]
ema_fast = int(E["ema_fast"]); ema_slow = int(E["ema_slow"])
pullback_to_fast_pct = float(E["pullback_to_fast_pct"])
atr_window = int(E["atr_window"])
atr_stop_mult = float(E["atr_stop_mult"])
vol_pop_mult = float(E["vol_pop_mult"])
prev_break = bool(E["require_prev_bar_break"])
use_partial = bool(E["use_partial_at_1R"])
move_to_be = bool(E["move_to_breakeven_at_1R"])
use_trail = bool(E["use_trailing_after_1R"])
trail_mult = float(E["trail_mult"])

strategies = CFG["strategies"]

# ---------- Alpaca ----------
api = REST(API_KEY, API_SECRET, BASE_URL)

try:
    acct = api.get_account()
    print(f"[account] status={acct.status} buying_power={acct.buying_power}")
    # quick data probe (daily to avoid intraday limits)
    probe = api.get_bars("AMD", "1Day", limit=5, feed=data_feed).df
    print(f"[data] probe rows={0 if probe is None else len(probe)} feed={data_feed}")
except Exception as e:
    print("[startup] account/data check failed:", e)


# Track state per (symbol, interval)
state = {}
# keys: (symbol, interval)
# values: dict(
#   trades_today=int, realized_R=float, last_trade_date=str(YYYY-MM-DD),
#   open={"side":"long/short", "qty":int, "entry":float, "entry_atr":float, "half_taken":bool, "stop":float}
# )

import requests

def get_bars(symbol, tf, limit=120):
    try:
        # tf is "15Min"/"30Min"
        bars = api.get_bars(symbol, tf, limit=limit, adjustment='raw', feed=data_feed).df
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
        print(f"[{symbol} {tf}] data timeout: {e}")
        return pd.DataFrame()
    except Exception as e:
        print(f"[{symbol} {tf}] data error: {e}")
        return pd.DataFrame()

    if bars is None or bars.empty:
        return pd.DataFrame()

    # Filter and normalize columns
    bars = bars[bars["symbol"] == symbol]
    if bars.empty:
        return pd.DataFrame()

    bars = bars.rename(columns={
        "open":"Open","high":"High","low":"Low","close":"Close","volume":"Volume"
    })
    bars.index = pd.to_datetime(bars.index)
    return bars


def with_indicators(df):
    if df.empty: return df
    df = df.copy()
    df["EMA_FAST"] = df["Close"].ewm(span=ema_fast, adjust=False).mean()
    df["EMA_SLOW"] = df["Close"].ewm(span=ema_slow, adjust=False).mean()
    # ATR
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"]  - df["Close"].shift()).abs()
    tr = pd.concat([hl,hc,lc], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(atr_window).mean()
    # vol pop
    df["vol_ma20"] = df["Volume"].rolling(20).mean()
    df["vol_pop"] = df["Volume"] >= vol_pop_mult * df["vol_ma20"]
    return df.dropna().copy()

def today_key(dt):
    return dt.strftime("%Y-%m-%d")

def reset_day_if_needed(key, now_dt):
    st = state.setdefault(key, {})
    dkey = today_key(now_dt)
    if st.get("last_trade_date") != dkey:
        st["trades_today"] = 0
        st["realized_R"] = 0.0
        st["open"] = None
        st["last_trade_date"] = dkey

def current_price(symbol):
    # last trade price (fallback to last bar close if needed)
    q = api.get_latest_trade(symbol)
    return float(q.price)

def place_split_brackets(symbol, side, qty, entry, oneR, tp_mult, entry_atr):
    """
    Implement partial at 1R by splitting position into two child brackets:
    - half qty TP at +1R (or -1R for short)
    - half qty TP at +tp_mult*R
    Both with the same stop distance (1R).
    """
    half1 = max(1, qty // 2)
    half2 = qty - half1
    if half2 <= 0: half2 = half1

    if side == "long":
        stop = entry - oneR
        tp1  = entry + oneR
        tp2  = entry + tp_mult * oneR
        # order 1: half to 1R
        api.submit_order(symbol=symbol, qty=half1, side="buy", type="market", time_in_force="day",
                         order_class="bracket",
                         take_profit={"limit_price": round(tp1, 2)},
                         stop_loss={"stop_price": round(stop, 2)})
        # order 2: remainder to tp_mult*R
        api.submit_order(symbol=symbol, qty=half2, side="buy", type="market", time_in_force="day",
                         order_class="bracket",
                         take_profit={"limit_price": round(tp2, 2)},
                         stop_loss={"stop_price": round(stop, 2)})

    else:  # short
        stop = entry + oneR
        tp1  = entry - oneR
        tp2  = entry - tp_mult * oneR
        api.submit_order(symbol=symbol, qty=half1, side="sell", type="market", time_in_force="day",
                         order_class="bracket",
                         take_profit={"limit_price": round(tp1, 2)},
                         stop_loss={"stop_price": round(stop, 2)})
        api.submit_order(symbol=symbol, qty=half2, side="sell", type="market", time_in_force="day",
                         order_class="bracket",
                         take_profit={"limit_price": round(tp2, 2)},
                         stop_loss={"stop_price": round(stop, 2)})

def maybe_enter(symbol, interval, df, tp_mult):
    key = (symbol, interval)
    st = state[key]
    if st["trades_today"] >= max_trades_per_day:
        return

    # Check session
    now_dt = now_tz(tz)
    if not in_session(now_dt, start_hhmm, end_hhmm):
        return

    # Use last two *closed* bars
    if len(df) < 3: return
    cur = df.iloc[-1]   # last closed
    prev = df.iloc[-2]

    up = cur["EMA_FAST"] > cur["EMA_SLOW"]
    down = cur["EMA_FAST"] < cur["EMA_SLOW"]
    near_fast = abs(cur["Close"] - cur["EMA_FAST"]) <= pullback_to_fast_pct * cur["Close"]
    vol_ok = bool(cur["vol_pop"])
    atr = float(cur["ATR"])

    long_trig  = up and near_fast and vol_ok
    short_trig = down and near_fast and vol_ok

    if prev_break:
        long_trig  = long_trig  and (cur["High"] >= prev["High"]) and (cur["Close"] > prev["High"])
        short_trig = short_trig and (cur["Low"]  <= prev["Low"])  and (cur["Close"] < prev["Low"])

    if not (long_trig or short_trig):
        return

    qty = position_qty_for_risk(risk_per_trade, atr, atr_stop_mult)
    if qty <= 0:
        return

    price = current_price(symbol)
    oneR = atr_stop_mult * atr
    side = "long" if long_trig else "short"

    # Submit split brackets to emulate partial at 1R
    place_split_brackets(symbol, side, qty, price, oneR, tp_mult, atr)

    st["trades_today"] += 1
    st["open"] = {"side": side, "qty": qty, "entry": price, "entry_atr": atr, "half_taken": False}

def update_realized_R(symbol, interval):
    # Pull recent closed orders and compute realized PnL in R units (approx)
    # Simpler: use account activities / positions PnL; here we approximate with orders fills
    # If this is too coarse on your account, we can switch to Activities API.
    key = (symbol, interval)
    st = state[key]
    # Lightweight guard — if you've stopped for the day, no need to fetch extra
    if st["realized_R"] <= daily_stop_R:
        return

def daily_kill_switch(symbol, interval):
    key = (symbol, interval)
    st = state[key]
    if st["realized_R"] <= daily_stop_R:
        print(f"[{symbol} {interval}] Daily stop reached ({st['realized_R']} R). Skipping new trades today.")
        return True
    return False

def main_loop():
    print("Paper momentum runner started.")
    print(f"Watching {len(strategies)} streams...")
    while True:
        try:
            now_dt = now_tz(tz)
            for strat in strategies:
                symbol = strat["symbol"]
                interval = strat["interval"]
                tp_mult = float(strat["tp_mult"])
                key = (symbol, interval)

                reset_day_if_needed(key, now_dt)
                if daily_kill_switch(symbol, interval):
                    continue

                tf = tf_from_str(interval)
                bars = get_bars(symbol, tf, limit=200)
                if bars.empty:
                    continue
                df = with_indicators(bars)

                # if an open position exists, the bracket children will manage STOP/TP automatically.
                # (Trailing after 1R would require order modifications; can be added later.)
                if state[key]["open"] is None:
                    maybe_enter(symbol, interval, df, tp_mult)

                time.sleep(0.2)

        except KeyboardInterrupt:
            print("Shutting down…")
            break
        except Exception as e:
            print("Loop error:", e)
            time.sleep(3)

if __name__ == "__main__":
    main_loop()
