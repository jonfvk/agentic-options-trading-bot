# gamma_scalping_bot.py

import os
import time
import logging
import requests
import yfinance as yf
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()
API_KEY = os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")
BASE_URL = os.getenv("APCA_BASE_URL", "https://paper-api.alpaca.markets")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
SYMBOL = os.getenv("SYMBOL", "AAPL")
USE_PAPER = True
ENABLE_GPT_LOGGING = True

alpaca = TradingClient(API_KEY, SECRET_KEY, paper=USE_PAPER)
openai_client = OpenAI(api_key=OPENAI_API_KEY)

HEADERS = {
    "APCA-API-KEY-ID": API_KEY,
    "APCA-API-SECRET-KEY": SECRET_KEY,
    "Content-Type": "application/json"
}

logging.basicConfig(
    format='[%(asctime)s] %(levelname)s: %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S',
)

def safe_float(val):
    if hasattr(val, 'iloc'):
        return float(val.iloc[0])
    return float(val)

def get_technical_indicators():
    data = yf.download(SYMBOL, period="3mo", interval="1d", progress=False)
    data.dropna(inplace=True)

    close = data["Close"].squeeze()
    high = data["High"].squeeze()
    low = data["Low"].squeeze()

    data["RSI"] = RSIIndicator(close).rsi()
    macd_obj = MACD(close)
    data["MACD"] = macd_obj.macd()
    data["MACD_signal"] = macd_obj.macd_signal()
    data["SMA50"] = SMAIndicator(close, window=50).sma_indicator()
    data["Channel_High"] = high.rolling(window=20).max()
    data["Channel_Low"] = low.rolling(window=20).min()

    last = data.iloc[-1]
    return {
        "Close": safe_float(last["Close"]),
        "RSI": safe_float(last["RSI"]),
        "MACD": safe_float(last["MACD"]),
        "MACD_signal": safe_float(last["MACD_signal"]),
        "SMA50": safe_float(last["SMA50"]),
        "Channel_High": safe_float(last["Channel_High"]),
        "Channel_Low": safe_float(last["Channel_Low"]),
    }

def get_positions():
    positions = alpaca.get_all_positions()
    stock, option = None, None
    for p in positions:
        if p.asset_class == "us_equity" and p.symbol == SYMBOL:
            stock = p
        elif p.asset_class == "option" and p.symbol.startswith(SYMBOL):
            option = p
    return stock, option

def get_option_contracts(symbol, min_expiry_date):
    url = f"{BASE_URL}/v2/options/contracts?underlying_symbols={symbol}&expiration_date_gte={min_expiry_date}&limit=100"
    resp = requests.get(url, headers=HEADERS)
    if resp.ok:
        return resp.json().get("option_contracts", [])
    else:
        logging.error(f"Failed to fetch options: {resp.status_code} {resp.text}")
        return []


def get_option_market_data(option_symbol):
    url = f"{BASE_URL}/v2/options/market_data/{option_symbol}"
    resp = requests.get(url, headers=HEADERS)
    if resp.ok:
        return resp.json()
    return None

def place_option_order(symbol, qty, side):
    url = f"{BASE_URL}/v2/orders"
    payload = {
        "symbol": symbol,
        "qty": qty,
        "side": side,
        "type": "market",
        "time_in_force": "day",
        "order_class": "simple",
        "asset_class": "option"
    }
    resp = requests.post(url, json=payload, headers=HEADERS)
    if resp.ok:
        logging.info(f"Placed option order: {symbol}")
        return True
    logging.error(f"Option order failed: {resp.status_code} {resp.text}")
    return False

def place_stock_order(qty, side):
    req = MarketOrderRequest(
        symbol=SYMBOL,
        qty=qty,
        side=side,
        time_in_force=TimeInForce.DAY
    )
    alpaca.submit_order(req)
    logging.info(f"Placed stock order: {side} {qty} {SYMBOL}")

def log_rationale(indicators, decision):
    if not ENABLE_GPT_LOGGING:
        return
    prompt = f"""
You are an expert options trader executing a delta-neutral gamma scalping strategy on {SYMBOL}.
Given the indicators:

- Price: ${indicators['Close']:.2f}
- RSI: {indicators['RSI']:.2f}
- MACD: {indicators['MACD']:.2f}
- MACD Signal: {indicators['MACD_signal']:.2f}
- SMA50: {indicators['SMA50']:.2f}
- Channel High: {indicators['Channel_High']:.2f}
- Channel Low: {indicators['Channel_Low']:.2f}

The bot decided to: {decision}

Explain the rationale behind this decision.
"""
    try:
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are a professional options trading strategist."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=300,
            temperature=0.5
        )
        rationale = response.choices[0].message.content.strip()
        logging.info(f"GPT Rationale: {rationale}")
    except Exception as e:
        logging.error(f"GPT rationale failed: {e}")

def place_long_put_and_hedge():
    today = pd.Timestamp.now().date()
    target_days_out = 45
    min_expiry = (today + pd.Timedelta(days=20)).strftime("%Y-%m-%d")

    options = get_option_contracts(SYMBOL, min_expiry)
    puts = [o for o in options if o["type"] == "put"]

    for p in puts:
        logging.info(f"Available put: {p['symbol']} expires {p['expiration_date']}")

    puts = [p for p in puts if (pd.to_datetime(p["expiration_date"]).date() - today).days >= 20]
    logging.info(f"Filtered puts count (20+ days out): {len(puts)}")

    if not puts:
        logging.error("No future-dated puts available.")
        return False

    selected_put = min(
        puts,
        key=lambda o: abs(float(o["strike_price"]) - get_technical_indicators()["Close"])
    )

    option_symbol = selected_put["symbol"]
    strike_price = selected_put["strike_price"]
    expiration = selected_put["expiration_date"]

    market_data = get_option_market_data(option_symbol)
    delta = abs(float(market_data["greeks"]["delta"])) if market_data and "greeks" in market_data else 0.5
    hedge_qty = int(round(100 * delta))

    logging.info(f"Selected put: {option_symbol}, strike {strike_price}, expiration {expiration}, delta {delta}")
    if place_option_order(option_symbol, 1, "buy"):
        place_stock_order(hedge_qty, OrderSide.BUY)
        return True
    return False

def manage_existing_option(option_pos):
    market_data = get_option_market_data(option_pos.symbol)
    if not market_data or "last" not in market_data:
        return
    current_price = float(market_data["last"]["price"])
    avg_price = float(option_pos.avg_entry_price)
    change_pct = (current_price - avg_price) / avg_price

    logging.info(f"Option PnL: {change_pct:.2%} | Current: {current_price}, Entry: {avg_price}")
    expiry_date = pd.to_datetime(option_pos.expire_date).date()
    days_to_expiry = (expiry_date - pd.Timestamp.now().date()).days

    if change_pct >= 0.30 or change_pct <= -0.20 or days_to_expiry <= 7:
        logging.info("Closing or rolling position.")
        place_option_order(option_pos.symbol, 1, "sell")
        stock_pos, _ = get_positions()
        if stock_pos:
            place_stock_order(int(stock_pos.qty), OrderSide.SELL)
        if days_to_expiry <= 7:
            place_long_put_and_hedge()

def enter_trade_if_conditions_met():
    indicators = get_technical_indicators()
    stock, option = get_positions()
    price, rsi, macd, macd_sig, sma50 = indicators["Close"], indicators["RSI"], indicators["MACD"], indicators["MACD_signal"], indicators["SMA50"]
    ch_high, ch_low = indicators["Channel_High"], indicators["Channel_Low"]
    pos_pct = (price - ch_low) / (ch_high - ch_low) if (ch_high - ch_low) else 0.5

    if not option and pos_pct > 0.7 and rsi > 50 and macd > macd_sig and price > sma50:
        logging.info("Conditions met: Entering new position.")
        success = place_long_put_and_hedge()
        if success:
            log_rationale(indicators, "Initiated Gamma Scalping Position")
    elif option:
        manage_existing_option(option)

def main():
    logging.info(f"Gamma Scalping Bot for {SYMBOL} started.")
    while True:
        try:
            enter_trade_if_conditions_met()
        except Exception as e:
            logging.error(f"Error: {e}")
        time.sleep(900)

if __name__ == "__main__":
    main()
