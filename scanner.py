
import os
import time
import html
import requests
import pandas as pd
import ta
from datetime import datetime, timezone

# ==========================================
# CONFIGURATION
# ==========================================

BINANCE_API = BASE_URL = "https://data-api.binance.vision"

MIN_24H_VOLUME_USDT = 5_000_000
SCAN_INTERVAL = "4h"
MAX_RESULTS = 5

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

SESSION = requests.Session()


# ==========================================
# BINANCE DATA CONNECTION
# ==========================================

def get_binance_data(endpoint, params=None):

    url = BINANCE_API + endpoint

    for attempt in range(3):

        try:
            response = SESSION.get(
                url,
                params=params,
                timeout=20
            )

            response.raise_for_status()

            return response.json()

        except requests.RequestException as error:

            print(
                f"BINANCE ERROR: {endpoint}: {error}"
            )

            if attempt == 2:
                raise

            time.sleep(3)

    return None


# ==========================================
# TELEGRAM CONNECTION
# ==========================================

def send_telegram(message):

    if not TELEGRAM_TOKEN:
        raise ValueError(
            "TELEGRAM_BOT_TOKEN is missing"
        )

    if not TELEGRAM_CHAT_ID:
        raise ValueError(
            "TELEGRAM_CHAT_ID is missing"
        )

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_TOKEN}/sendMessage"
    )

    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }

    response = requests.post(
        url,
        json=payload,
        timeout=30
    )

    print(
        "TELEGRAM HTTP STATUS:",
        response.status_code
    )

    print(
        "TELEGRAM RESPONSE:",
        response.text
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("ok"):
        raise RuntimeError(
            "Telegram rejected the message"
        )

    print(
        "TELEGRAM MESSAGE DELIVERED SUCCESSFULLY"
    )

    return True


# ==========================================
# ELIGIBLE TRADING PAIRS
# ==========================================

def get_eligible_pairs():

    print("FETCHING BINANCE TRADING PAIRS...")

    info = get_binance_data(
        "/api/v3/exchangeInfo"
    )

    if not info:
        raise RuntimeError(
            "Could not retrieve Binance exchange information"
        )

    pairs = [
        symbol["symbol"]
        for symbol in info["symbols"]
        if (
            symbol["quoteAsset"] == "USDT"
            and symbol["status"] == "TRADING"
            and symbol["isSpotTradingAllowed"]
        )
    ]

    tickers = get_binance_data(
        "/api/v3/ticker/24hr"
    )

    if not tickers:
        raise RuntimeError(
            "Could not retrieve Binance 24-hour ticker data"
        )

    volume_map = {
        ticker["symbol"]: float(
            ticker["quoteVolume"]
        )
        for ticker in tickers
    }

    eligible = [
        pair
        for pair in pairs
        if volume_map.get(pair, 0)
        >= MIN_24H_VOLUME_USDT
    ]

    print(
        f"ELIGIBLE USDT PAIRS: {len(eligible)}"
    )

    return eligible


# ==========================================
# CANDLE DATA
# ==========================================

def get_klines(symbol, interval, limit=101):

    data = get_binance_data(
        "/api/v3/klines",
        {
            "symbol": symbol,
            "interval": interval,
            "limit": limit
        }
    )

    if not data:
        return None

    columns = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_vol",
        "trades",
        "taker_buy_base",
        "taker_buy_quote",
        "ignore"
    ]

    df = pd.DataFrame(
        data,
        columns=columns
    )

    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_vol"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove the latest candle because it may
    # still be forming and is not confirmed.

    if len(df) > 1:
        df = df.iloc[:-1].copy()

    df = df.dropna(
        subset=numeric_columns
    ).reset_index(drop=True)

    return df


# ==========================================
# TECHNICAL INDICATORS
# ==========================================

def calculate_indicators(df):

    if df is None or len(df) < 50:
        return None

    df = df.copy()

    df["ema7"] = ta.trend.ema_indicator(
        df["close"],
        window=7
    )

    df["ema14"] = ta.trend.ema_indicator(
        df["close"],
        window=14
    )

    df["ema28"] = ta.trend.ema_indicator(
        df["close"],
        window=28
    )

    df["ema50"] = ta.trend.ema_indicator(
        df["close"],
        window=50
    )

    df["rsi"] = ta.momentum.rsi(
        df["close"],
        window=14
    )

    macd = ta.trend.MACD(
        df["close"]
    )

    df["macd_hist"] = macd.macd_diff()

    df["atr"] = ta.volatility.average_true_range(
        df["high"],
        df["low"],
        df["close"],
        window=14
    )

    return df


# ==========================================
# BULLISH OPPORTUNITY SCORING
# ==========================================

def score_opportunity(coin_df, btc_df):

    latest = coin_df.iloc[-1]
    previous = coin_df.iloc[-2]

    btc_latest = btc_df.iloc[-1]

    score = 0

    reasons = []
    risks = []

    # RSI

    if latest["rsi"] > 52:

        score += 10

        reasons.append(
            f"RSI {latest['rsi']:.1f} (>52)"
        )

    # MACD

    if (
        latest["macd_hist"] > 0
        and latest["macd_hist"]
        > previous["macd_hist"]
    ):

        score += 6

        reasons.append(
            "MACD histogram expanding"
        )

    # EMA ALIGNMENT

    if (
        latest["ema7"]
        > latest["ema14"]
        > latest["ema28"]
    ):

        score += 12

        reasons.append(
            "Perfect EMA alignment"
        )

    # PRICE STRUCTURE

    if (
        latest["close"] > latest["ema28"]
        and latest["close"] > latest["ema50"]
    ):

        score += 12

        reasons.append(
            "Price above key EMAs"
        )

    # RELATIVE STRENGTH AGAINST BTC

    coin_return = (
        latest["close"]
        / coin_df.iloc[-10]["close"]
    ) - 1

    btc_return = (
        btc_latest["close"]
        / btc_df.iloc[-10]["close"]
    ) - 1

    rs_diff = (
        coin_return - btc_return
    ) * 100

    if rs_diff > 0:

        score += min(
            24,
            int(rs_diff * 3)
        )

        reasons.append(
            f"Outperforming BTC by {rs_diff:.2f}%"
        )

    # BTC RESILIENCE

    if (
        btc_return < -0.01
        and coin_return >= -0.005
    ):

        score += 8

        reasons.append(
            "High BTC resilience"
        )

    # VOLUME EXPANSION

    average_volume = (
        coin_df["quote_vol"]
        .rolling(20)
        .mean()
        .iloc[-1]
    )

    if (
        pd.notna(average_volume)
        and average_volume > 0
        and latest["quote_vol"]
        > average_volume * 1.2
    ):

        score += 12

        reasons.append(
            "Volume expansion"
        )

    # ATR VOLATILITY

    atr_pct = (
        latest["atr"]
        / latest["close"]
    ) * 100

    if 1.0 < atr_pct < 8.0:

        score += 6

    else:

        risks.append(
            f"Extreme volatility: ATR {atr_pct:.2f}%"
        )

    # BASE SCORE

    score += 4

    # SIGNAL CLASSIFICATION

    status = "NO TRADE"

    if (
        score >= 75
        and latest["rsi"] > 55
    ):

        status = "CONFIRMED BULLISH"

    elif (
        score >= 60
        and latest["rsi"] > 50
    ):

        status = "EARLY BULLISH"

    if not reasons:

        risks.append(
            "Insufficient technical evidence"
        )

    return {
        "score": score,
        "status": status,
        "price": latest["close"],
        "rsi": latest["rsi"],
        "rs_diff": rs_diff,
        "atr_pct": atr_pct,
        "reasons": reasons,
        "risks": risks
    }


# ==========================================
# TELEGRAM REPORT GENERATOR
# ==========================================

def format_telegram_message(
    results,
    btc_price,
    scanned_count
):

    now = datetime.now(
        timezone.utc
    ).strftime(
        "%Y-%m-%d %H:%M UTC"
    )

    message = (
        "🚀 <b>CRYPTO INTELLIGENCE SCANNER</b>\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        f"📅 {now}\n"
        f"🟠 BTC: ${btc_price:,.2f}\n"
        f"🔎 Pairs scanned: {scanned_count}\n\n"
    )

    if not results:

        message += (
            "⚪ <b>NO TRADE</b>\n\n"
            "No qualified bullish opportunities "
            "were identified in this scan.\n\n"
            "The scanner is operational."
        )

        return message

    message += (
        f"🏆 <b>TOP {len(results)} OPPORTUNITIES</b>\n\n"
    )

    for index, result in enumerate(results, 1):

        symbol = html.escape(
            result["symbol"]
        )

        message += (
            f"🏆 <b>RANK #{index}: {symbol}</b>\n"
            f"📊 Score: {result['score']}/100\n"
            f"📌 Status: <b>{result['status']}</b>\n"
            f"💰 Price: ${result['price']:,.8f}\n"
            f"📈 RSI: {result['rsi']:.2f}\n"
            f"⚖️ RS vs BTC: {result['rs_diff']:+.2f}%\n"
            f"📉 ATR: {result['atr_pct']:.2f}%\n\n"
            "<b>Technical Evidence:</b>\n"
        )

        for reason in result["reasons"]:

            message += f"• {reason}\n"

        if result["risks"]:

            message += "\n<b>Risk Observations:</b>\n"

            for risk in result["risks"]:

                message += f"⚠️ {risk}\n"

        message += "\n━━━━━━━━━━━━━━━━━━━━\n\n"

    message += (
        "⚠️ <i>Research signals only. "
        "Not guaranteed trading outcomes.</i>"
    )

    return message


# ==========================================
# MAIN SCANNER
# ==========================================

def main():

    print("====================================")
    print("CRYPTO INTELLIGENCE SCANNER STARTED")
    print("====================================")

    print("Checking Telegram configuration...")

    if not TELEGRAM_TOKEN:
        raise ValueError(
            "TELEGRAM_BOT_TOKEN is missing"
        )

    if not TELEGRAM_CHAT_ID:
        raise ValueError(
            "TELEGRAM_CHAT_ID is missing"
        )

    print("Telegram configuration detected.")

    # GET BTC REFERENCE DATA

    print("Fetching BTC 4H market data...")

    btc_df = get_klines(
        "BTCUSDT",
        SCAN_INTERVAL,
        101
    )

    if btc_df is None or len(btc_df) < 50:

        raise RuntimeError(
            "Insufficient BTC market data"
        )

    btc_price = btc_df.iloc[-1]["close"]

    print(
        f"BTC PRICE: ${btc_price:,.2f}"
    )

    # GET ELIGIBLE PAIRS

    pairs = get_eligible_pairs()

    if not pairs:

        raise RuntimeError(
            "No eligible Binance USDT pairs found"
        )

    opportunities = []

    scanned_count = 0

    # SCAN MARKET

    for symbol in pairs:

        if symbol == "BTCUSDT":
            continue

        try:

            df = get_klines(
                symbol,
                SCAN_INTERVAL,
                101
            )

            if df is None or len(df) < 50:

                print(
                    f"SKIPPED {symbol}: insufficient data"
                )

                continue

            df = calculate_indicators(df)

            if df is None:

                continue

            result = score_opportunity(
                df,
                btc_df
            )

            scanned_count += 1

            result["symbol"] = symbol

            print(
                f"{symbol}: "
                f"Score {result['score']} | "
                f"{result['status']}"
            )

            if result["score"] >= 60:

                opportunities.append(result)

            time.sleep(0.15)

        except requests.RequestException as error:

            print(
                f"DATA ERROR {symbol}: {error}"
            )

            continue

        except Exception as error:

            print(
                f"SCANNING ERROR {symbol}: {error}"
            )

            continue

    # RANK OPPORTUNITIES

    opportunities.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    top_opportunities = opportunities[
        :MAX_RESULTS
    ]

    print(
        f"PAIRS SUCCESSFULLY SCANNED: {scanned_count}"
    )

    print(
        f"QUALIFIED OPPORTUNITIES: {len(opportunities)}"
    )

    # GENERATE REPORT

    message = format_telegram_message(
        top_opportunities,
        btc_price,
        scanned_count
    )

    # SEND TELEGRAM REPORT

    print("SENDING SCANNER REPORT TO TELEGRAM...")

    send_telegram(message)

    print("====================================")
    print("SCANNER COMPLETED SUCCESSFULLY")
    print("====================================")


# ==========================================
# EXECUTION AND ERROR REPORTING
# ==========================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("FATAL SCANNER ERROR:", repr(error))

        error_message = (
            "🚨 <b>CRYPTO SCANNER ERROR</b>\n\n"
            f"<code>{html.escape(str(error)[:2500])}</code>\n\n"
            "Check the GitHub Actions execution log."
        )

        try:

            send_telegram(error_message)

        except Exception as telegram_error:

            print(
                "ERROR REPORT DELIVERY FAILED:",
                repr(telegram_error)
            )

        raise
