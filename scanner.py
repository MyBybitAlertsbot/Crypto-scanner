import os
import json
import time
import requests
import pandas as pd
import ta
from datetime import datetime

BINANCE_API = "https://api.binance.com"
MIN_24H_VOLUME_USDT = 5_000_000
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
STATE_FILE = "scanner_state.json"

def get_binance_data(endpoint, params=None):
    try:
        r = requests.get(f"{BINANCE_API}{endpoint}", params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return None

def get_eligible_pairs():
    info = get_binance_data("/api/v3/exchangeInfo")
    if not info: return []
    pairs = [s['symbol'] for s in info['symbols'] if s['quoteAsset'] == 'USDT' and s['status'] == 'TRADING']
    tickers = get_binance_data("/api/v3/ticker/24hr")
    if not tickers: return []
    volume_map = {t['symbol']: float(t['quoteVolume']) for t in tickers}
    return [p for p in pairs if volume_map.get(p, 0) >= MIN_24H_VOLUME_USDT]

def get_klines(symbol, interval, limit=200):
    data = get_binance_data("/api/v3/klines", {"symbol": symbol, "interval": interval, "limit": limit})
    if not data: return None
    df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'quote_vol', 'trades', 'taker_buy_base', 'taker_buy_quote', 'ignore'])
    for col in ['open', 'high', 'low', 'close', 'volume', 'quote_vol']:
        df[col] = df[col].astype(float)
    return df

def calculate_indicators(df):
    if df is None or len(df) < 50: return None
    df['ema7'] = ta.trend.ema_indicator(df['close'], window=7)
    df['ema14'] = ta.trend.ema_indicator(df['close'], window=14)
    df['ema28'] = ta.trend.ema_indicator(df['close'], window=28)
    df['ema50'] = ta.trend.ema_indicator(df['close'], window=50)
    df['rsi'] = ta.momentum.rsi(df['close'], window=14)
    macd = ta.trend.MACD(df['close'])
    df['macd_hist'] = macd.macd_diff()
    df['atr'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
    return df

def score_opportunity(coin_df, btc_df_4h):
    score = 0
    reasons = []
    risks = []
    latest = coin_df.iloc[-1]
    prev = coin_df.iloc[-2]
    btc_latest = btc_df_4h.iloc[-1]
    
    if latest['rsi'] > 52:
        score += 10
        reasons.append(f"RSI {latest['rsi']:.1f} (>52)")
    if latest['macd_hist'] > 0 and latest['macd_hist'] > prev['macd_hist']:
        score += 6
        reasons.append("MACD Histogram expanding")
    if latest['ema7'] > latest['ema14'] > latest['ema28']:
        score += 12
        reasons.append("Perfect EMA alignment")
    if latest['close'] > latest['ema28'] and latest['close'] > latest['ema50']:
        score += 12
        reasons.append("Price above key EMAs")
        
    coin_ret = (latest['close'] / coin_df.iloc[-10]['close']) - 1
    btc_ret = (btc_latest['close'] / btc_df_4h.iloc[-10]['close']) - 1
    rs_diff = (coin_ret - btc_ret) * 100
    if rs_diff > 0:
        score += min(24, int(rs_diff * 3))
        reasons.append(f"Outperforming BTC by {rs_diff:.1f}%")
    if btc_ret < -0.01 and coin_ret >= -0.005:
        score += 8
        reasons.append("High BTC Resilience")
        
    avg_vol = coin_df['quote_vol'].rolling(20).mean().iloc[-1]
    if latest['quote_vol'] > avg_vol * 1.2:
        score += 12
        reasons.append("Volume expansion")
        
    atr_pct = (latest['atr'] / latest['close']) * 100
    if 1.0 < atr_pct < 8.0:
        score += 6
    else:
        risks.append(f"Extreme volatility (ATR {atr_pct:.1f}%)")
    score += 4 
    
    status = "NO TRADE"
    if score >= 75 and latest['rsi'] > 55: status = "CONFIRMED BULLISH"
    elif score >= 60 and latest['rsi'] > 50: status = "EARLY BULLISH"
    if not reasons: risks.append("Insufficient technical evidence")
        
    return {"score": score, "status": status, "price": latest['close'], "rsi": latest['rsi'], "rs_diff": rs_diff, "reasons": reasons, "risks": risks}

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f: return json.load(f)
    return {"sent_alerts": {}}

def save_state(state):
    with open(STATE_FILE, 'w') as f: json.dump(state, f)

def send_telegram(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID: return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    requests.post(url, data=payload)

def format_telegram_message(results, btc_price):
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    msg = f"🚀 <b>CRYPTO INTELLIGENCE SCANNER</b>\n📅 {now}\n🟠 BTC: ${btc_price:,.2f}\n\n"
    if not results:
        msg += "⚪ <b>NO TRADE</b>\nNo qualified opportunities at this time."
        return msg
    for i, res in enumerate(results[:5]):
        msg += f"🏆 <b>RANK #{i+1}: {res['symbol']}</b>\n"
        msg += f"Score: {res['score']}/100 | Status: <b>{res['status']}</b>\n"
        msg += f"💰 Price: ${res['price']:,.4f} | RS vs BTC: +{res['rs_diff']:.1f}%\n\n"
        msg += "📊 <i>Technical Evidence:</i>\n"
        for r in res['reasons'][:3]: msg += f"• {r}\n"
        if res['risks']:
            msg += "\n⚠️ <i>Risk Observations:</i>\n"
            for risk in res['risks']: msg += f"• {risk}\n"
        msg += "\n" + "-"*25 + "\n"
    return msg

def main():
    state = load_state()
    btc_df_4h = get_klines("BTCUSDT", "4h", 100)
    if btc_df_4h is None: return
    btc_price = btc_df_4h.iloc[-1]['close']
    pairs = get_eligible_pairs()
    opportunities = []
    for symbol in pairs:
        if symbol == "BTCUSDT": continue
        time.sleep(0.1) 
        df_4h = get_klines(symbol, "4h", 100)
        if df_4h is None: continue
        df_4h = calculate_indicators(df_4h)
        if df_4h is None: continue
        result = score_opportunity(df_4h, btc_df_4h)
        if result['score'] >= 60:
            result['symbol'] = symbol
            opportunities.append(result)
    opportunities.sort(key=lambda x: x['score'], reverse=True)
    top_opps = []
    for opp in opportunities[:5]:
        last_sent = state['sent_alerts'].get(opp['symbol'], {})
        if last_sent.get('score', 0) < opp['score'] - 5 or not last_sent:
            top_opps.append(opp)
            state['sent_alerts'][opp['symbol']] = {"score": opp['score'], "time": time.time()}
    msg = format_telegram_message(top_opps, btc_price)
    send_telegram(msg)
    save_state(state)

if __name__ == "__main__":
    main()
