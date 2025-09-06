import yaml
import alpaca_trade_api as tradeapi

# Load config
with open("config.yml", "r") as f:
    config = yaml.safe_load(f)

mode = config["alpaca"]["mode"]
base_url = config["alpaca"]["paper_base_url"] if mode == "paper" else config["alpaca"]["live_base_url"]
api_key = config["alpaca"]["paper_api_key"] if mode == "paper" else config["alpaca"]["live_api_key"]
api_secret = config["alpaca"]["paper_api_secret"] if mode == "paper" else config["alpaca"]["live_api_secret"]

# Connect to Alpaca
api = tradeapi.REST(api_key, api_secret, base_url, api_version="v2")

# Fetch account info
account = api.get_account()
print("Account status:", account.status)
print("Equity:", account.equity)

# Fetch latest price for symbol
symbol = config["trading"]["symbol"]
barset = api.get_bars(symbol, "1Min", limit=1)
for bar in barset:
    print(f"Latest {symbol} price: {bar.c}")
