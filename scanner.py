
import os
import time
import requests
import numpy as np
from datetime import datetime, timezone

# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "https://api.bytick.com"
CATEGORY = "spot"

MIN_TURNOVER_USDT = 1_000_000
MAX_DEEP_SCAN = 100
CANDLE_LIMIT_4H = 600
REQUEST_DELAY = 0.15

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

session = requests.Session()
session.headers.update({
    "User-Agent": "IndependentBullishCoinScanner/1.0",
    "Accept": "application/json"
})


# ============================================================
# BYBIT API
# ============================================================

def api_get(path, params):
    url = BASE_URL + path

    for attempt in range(4):
        try:
            response = session.get(
                url,
                params=params,
                timeout=30
            )

            if response.status_code == 403:
                print(
                    "BYBIT 403 RESPONSE:",
                    response.text[:1000]
                )

            if response.status_code == 429:
                print("Bybit rate limit reached. Waiting.")
                time.sleep(5 * (attempt + 1))
                continue

            response.raise_for_status()

            data = response.json()

            if data.get("retCode") != 0:
                raise RuntimeError(
                    "Bybit API error: " +
                    str(data.get("retMsg"))
                )

            return data.get("result", {})

        except requests.RequestException as error:
            print(
                f"API request attempt {attempt + 1} failed: {error}"
            )

            if attempt == 3:
                raise

            time.sleep(2 * (attempt + 1))

    raise RuntimeError("Bybit API request failed after retries.")


def get_all_spot_instruments():
    instruments = []
    cursor = None

    while True:
        params = {
            "category": CATEGORY,
            "limit": 1000
        }

        if cursor:
            params["cursor"] = cursor

        result = api_get(
            "/v5/market/instruments-info",
            params
        )

        instruments.extend(result.get("list", []))

        cursor = result.get("nextPageCursor")

        if not cursor:
            break

        time.sleep(REQUEST_DELAY)

    return instruments


def get_all_tickers():
    result = api_get(
        "/v5/market/tickers",
        {"category": CATEGORY}
    )

    return result.get("list", [])


def get_candles(symbol, interval, limit):
    result = api_get(
        "/v5/market/kline",
        {
            "category": CATEGORY,
            "symbol": symbol,
            "interval": interval,
            "limit": min(limit, 1000)
        }
    )

    rows = result.get("list", [])

    if len(rows) < 3:
        return []

    rows = sorted(
        rows,
        key=lambda row: int(row[0])
    )

    # Exclude the newest potentially unfinished candle.
    rows = rows[:-1]

    candles = []

    for row in rows:
        try:
            candle = {
                "time": int(row[0]),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5])
            }

            if candle["close"] > 0:
                candles.append(candle)

        except (ValueError, TypeError, IndexError):
            continue

    return candles


# ============================================================
# TECHNICAL INDICATORS
# ============================================================

def ema(values, period):
    values = np.asarray(values, dtype=float)

    if len(values) < period:
        return np.array([])

    alpha = 2.0 / (period + 1)

    output = np.zeros(len(values))
    output[0] = values[0]

    for i in range(1, len(values)):
        output[i] = (
            alpha * values[i] +
            (1 - alpha) * output[i - 1]
        )

    return output


def calculate_rsi(values, period=14):
    values = np.asarray(values, dtype=float)

    if len(values) < period + 2:
        return None

    changes = np.diff(values)

    gains = np.maximum(changes, 0)
    losses = np.maximum(-changes, 0)

    average_gain = np.mean(gains[-period:])
    average_loss = np.mean(losses[-period:])

    if average_loss == 0:
        return 100.0

    relative_strength = average_gain / average_loss

    return 100 - (
        100 / (1 + relative_strength)
    )


def calculate_atr(candles, period=14):
    if len(candles) < period + 2:
        return None

    highs = np.array(
        [c["high"] for c in candles],
        dtype=float
    )

    lows = np.array(
        [c["low"] for c in candles],
        dtype=float
    )

    closes = np.array(
        [c["close"] for c in candles],
        dtype=float
    )

    previous_closes = closes[:-1]

    true_ranges = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(
            np.abs(highs[1:] - previous_closes),
            np.abs(lows[1:] - previous_closes)
        )
    )

    return float(np.mean(true_ranges[-period:]))


def calculate_macd(values):
    values = np.asarray(values, dtype=float)

    if len(values) < 35:
        return None, None, None

    fast = ema(values, 12)
    slow = ema(values, 26)

    macd_line = fast - slow
    signal_line = ema(macd_line, 9)

    histogram = macd_line - signal_line

    return (
        float(macd_line[-1]),
        float(signal_line[-1]),
        float(histogram[-1])
    )


def calculate_relative_volume(candles, period=20):
    volumes = np.array(
        [c["volume"] for c in candles],
        dtype=float
    )

    if len(volumes) < period + 1:
        return None

    average_volume = float(
        np.mean(volumes[-period - 1:-1])
    )

    if average_volume <= 0:
        return None

    return float(
        volumes[-1] / average_volume
    )


# ============================================================
# BITCOIN INDEPENDENCE ANALYSIS
# ============================================================

def aligned_returns(coin_candles, btc_candles):
    coin_prices = {
        c["time"]: c["close"]
        for c in coin_candles
    }

    btc_prices = {
        c["time"]: c["close"]
        for c in btc_candles
    }

    common_times = sorted(
        set(coin_prices) & set(btc_prices)
    )

    if len(common_times) < 3:
        return None, None

    coin_values = np.array(
        [coin_prices[t] for t in common_times],
        dtype=float
    )

    btc_values = np.array(
        [btc_prices[t] for t in common_times],
        dtype=float
    )

    coin_returns = (
        coin_values[1:] / coin_values[:-1]
    ) - 1

    btc_returns = (
        btc_values[1:] / btc_values[:-1]
    ) - 1

    valid = (
        np.isfinite(coin_returns) &
        np.isfinite(btc_returns)
    )

    return (
        coin_returns[valid],
        btc_returns[valid]
    )


def calculate_correlation_beta(coin, btc):
    if len(coin) < 30:
        return None, None

    coin_std = float(np.std(coin))
    btc_std = float(np.std(btc))

    if coin_std == 0 or btc_std == 0:
        return None, None

    correlation = float(
        np.corrcoef(coin, btc)[0, 1]
    )

    btc_variance = float(np.var(btc))

    if btc_variance <= 0:
        return correlation, None

    beta = float(
        np.cov(coin, btc, ddof=1)[0, 1] /
        btc_variance
    )

    return correlation, beta


def independence_metrics(coin_candles, btc_candles):
    coin_returns, btc_returns = aligned_returns(
        coin_candles,
        btc_candles
    )

    # Require sufficient data for a genuine 90-day window.
    if coin_returns is None or len(coin_returns) < 540:
        return None

    coin_30 = coin_returns[-180:]
    btc_30 = btc_returns[-180:]

    coin_90 = coin_returns[-540:]
    btc_90 = btc_returns[-540:]

    corr30, beta30 = calculate_correlation_beta(
        coin_30,
        btc_30
    )

    corr90, beta90 = calculate_correlation_beta(
        coin_90,
        btc_90
    )

    if any(v is None for v in [
        corr30, corr90, beta30, beta90
    ]):
        return None

    coin_return_30 = np.prod(1 + coin_30) - 1
    btc_return_30 = np.prod(1 + btc_30) - 1

    coin_return_90 = np.prod(1 + coin_90) - 1
    btc_return_90 = np.prod(1 + btc_90) - 1

    relative_30 = float(
        coin_return_30 - btc_return_30
    )

    relative_90 = float(
        coin_return_90 - btc_return_90
    )

    btc_down = btc_90 < 0

    downside_advantage = None
    downside_beta = None

    if np.sum(btc_down) >= 20:
        coin_down = coin_90[btc_down]
        btc_down_returns = btc_90[btc_down]

        downside_advantage = float(
            np.mean(coin_down) -
            np.mean(btc_down_returns)
        )

        variance = float(
            np.var(btc_down_returns)
        )

        if variance > 0:
            downside_beta = float(
                np.cov(
                    coin_down,
                    btc_down_returns,
                    ddof=1
                )[0, 1] / variance
            )

    return {
        "corr30": corr30,
        "corr90": corr90,
        "beta30": beta30,
        "beta90": beta90,
        "relative30": relative_30,
        "relative90": relative_90,
        "downside_advantage": downside_advantage,
        "downside_beta": downside_beta
    }


# ============================================================
# COIN ANALYSIS
# ============================================================

def analyse_coin(symbol, turnover, btc_candles):
    time.sleep(REQUEST_DELAY)

    candles_4h = get_candles(
        symbol, "240", CANDLE_LIMIT_4H
    )

    if len(candles_4h) < 550:
        return None

    candles_1h = get_candles(symbol, "60", 100)
    candles_15m = get_candles(symbol, "15", 100)
    candles_daily = get_candles(symbol, "D", 100)

    if min(
        len(candles_1h),
        len(candles_15m),
        len(candles_daily)
    ) < 30:
        return None

    closes_4h = np.array(
        [c["close"] for c in candles_4h]
    )

    closes_1h = np.array(
        [c["close"] for c in candles_1h]
    )

    closes_15m = np.array(
        [c["close"] for c in candles_15m]
    )

    closes_daily = np.array(
        [c["close"] for c in candles_daily]
    )

    price = float(closes_4h[-1])

    if price <= 0:
        return None

    ema20_4h = ema(closes_4h, 20)
    ema50_4h = ema(closes_4h, 50)
    ema20_1h = ema(closes_1h, 20)
    ema20_daily = ema(closes_daily, 20)

    if any(len(v) == 0 for v in [
        ema20_4h,
        ema50_4h,
        ema20_1h,
        ema20_daily
    ]):
        return None

    rsi_4h = calculate_rsi(closes_4h)
    rsi_1h = calculate_rsi(closes_1h)
    rsi_15m = calculate_rsi(closes_15m)

    macd, macd_signal, macd_hist = calculate_macd(
        closes_4h
    )

    atr = calculate_atr(candles_4h)
    rvol = calculate_relative_volume(candles_4h)

    if any(v is None for v in [
        rsi_4h,
        rsi_1h,
        rsi_15m,
        macd,
        macd_signal,
        macd_hist,
        atr,
        rvol
    ]):
        return None

    independence = independence_metrics(
        candles_4h,
        btc_candles
    )

    if independence is None:
        return None

    trend_4h = (
        price > ema20_4h[-1] >
        ema50_4h[-1]
    )

    trend_1h = (
        closes_1h[-1] > ema20_1h[-1]
    )

    trend_daily = (
        closes_daily[-1] > ema20_daily[-1]
    )

    momentum = (
        macd_hist > 0 and
        rsi_4h >= 50
    )

    not_overbought = rsi_4h < 75
    active_volume = rvol >= 1.0

    if not all([
        trend_4h,
        trend_1h,
        trend_daily,
        momentum,
        not_overbought,
        active_volume
    ]):
        return None

    independent = (
        independence["corr30"] <= 0.55 and
        independence["corr90"] <= 0.60 and
        independence["beta30"] <= 0.80 and
        independence["relative30"] > 0 and
        independence["relative90"] > 0
    )

    resilient = (
        independence["relative30"] > 0 and
        independence["relative90"] > 0 and
        independence["downside_advantage"] is not None and
        independence["downside_advantage"] > 0
    )

    if independent:
        category = "A: INDEPENDENT BULLISH"

    elif resilient:
        category = "B: RESILIENT BULLISH"

    else:
        return None

    score = 0

    score += 20 if trend_4h else 0
    score += 12 if trend_1h else 0
    score += 8 if trend_daily else 0
    score += 12 if macd_hist > 0 else 0
    score += 8 if 50 <= rsi_4h <= 68 else 0
    score += 8 if rvol >= 1.5 else 4
    score += 15 if independent else 8
    score += 10 if independence["relative30"] > 0 else 0
    score += 7 if independence["relative90"] > 0 else 0

    confirmed = (
        trend_4h and
        trend_1h and
        trend_daily and
        macd_hist > 0 and
        rsi_4h >= 52 and
        rvol >= 1.2
    )

    signal = (
        "CONFIRMED BULLISH SETUP"
        if confirmed
        else "EARLY WATCH"
    )

    stop_reference = max(
        0.0,
        price - (1.5 * atr)
    )

    target_1 = price + (2.0 * atr)
    target_2 = price + (3.0 * atr)

    return {
        "symbol": symbol,
        "price": price,
        "turnover": turnover,
        "category": category,
        "score": score,
        "signal": signal,
        "rsi4h": rsi_4h,
        "rsi1h": rsi_1h,
        "rsi15m": rsi_15m,
        "rvol": rvol,
        "corr30": independence["corr30"],
        "corr90": independence["corr90"],
        "beta30": independence["beta30"],
        "beta90": independence["beta90"],
        "relative30": independence["relative30"],
        "relative90": independence["relative90"],
        "downside_advantage": independence["downside_advantage"],
        "stop": stop_reference,
        "target1": target_1,
        "target2": target_2
    }


# ============================================================
# REPORTING
# ============================================================

def format_price(value):
    if value >= 100:
        return f"{value:,.2f}"

    if value >= 1:
        return f"{value:.4f}"

    if value >= 0.01:
        return f"{value:.6f}"

    return f"{value:.8f}"


def build_report(results, eligible_count, scanned_count):
    now = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        "INDEPENDENT BULLISH COIN SCANNER",
        f"Scan time: {now}",
        "",
        f"Eligible USDT markets: {eligible_count}",
        f"Deep analysis completed: {scanned_count}",
        f"Qualifying coins: {len(results)}",
        ""
    ]

    if not results:
        lines.extend([
            "NO QUALIFYING SETUP",
            "NO TRADE.",
            "No coin passed the current screening rules."
        ])

        return "\n".join(lines)

    for rank, coin in enumerate(results[:10], start=1):
        lines.extend([
            f"RANK #{rank}: {coin['symbol']}",
            f"Category: {coin['category']}",
            f"Score: {coin['score']}/100",
            f"Signal: {coin['signal']}",
            f"Price: {format_price(coin['price'])}",
            (
                "BTC correlation: "
                f"30D {coin['corr30']:.2f} | "
                f"90D {coin['corr90']:.2f}"
            ),
            (
                "BTC beta: "
                f"30D {coin['beta30']:.2f} | "
                f"90D {coin['beta90']:.2f}"
            ),
            (
                "Relative strength vs BTC: "
                f"30D {coin['relative30'] * 100:.2f}% | "
                f"90D {coin['relative90'] * 100:.2f}%"
            ),
            (
                "RSI: "
                f"15m {coin['rsi15m']:.1f} | "
                f"1h {coin['rsi1h']:.1f} | "
                f"4h {coin['rsi4h']:.1f}"
            ),
            f"4h relative volume: {coin['rvol']:.2f}x",
            f"24h turnover: ${coin['turnover']:,.0f}",
            f"Stop reference: {format_price(coin['stop'])}",
            f"Target reference 1: {format_price(coin['target1'])}",
            f"Target reference 2: {format_price(coin['target2'])}",
            ""
        ])

    lines.extend([
        "IMPORTANT",
        "These are analytical signals, not trade instructions.",
        "Historical BTC correlation and beta can change.",
        "ATR-based levels are estimates, not guarantees.",
        "Check liquidity, spread, fees and market conditions."
    ])

    return "\n".join(lines)


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials are not configured.")
        print(message)
        return

    url = (
        "https://api.telegram.org/bot" +
        TELEGRAM_TOKEN +
        "/sendMessage"
    )

    chunks = [
        message[i:i + 3900]
        for i in range(0, len(message), 3900)
    ]

    for chunk in chunks:
        response = requests.post(
            url,
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": chunk
            },
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        if not result.get("ok"):
            raise RuntimeError(
                "Telegram delivery failed: " +
                str(result)
            )

        time.sleep(0.5)


# ============================================================
# MAIN SCANNER
# ============================================================

def main():
    print("Starting Bybit spot market scan...")

    instruments = get_all_spot_instruments()
    tickers = get_all_tickers()

    ticker_map = {
        item["symbol"]: item
        for item in tickers
    }

    excluded_base_coins = {
        "USDC",
        "USDE",
        "USDT",
        "BUSD",
        "DAI",
        "TUSD",
        "FDUSD"
    }

    eligible = []

    # Screen all active USDT spot markets using ticker data.
    for instrument in instruments:
        symbol = instrument.get("symbol", "")

        if not symbol.endswith("USDT"):
            continue

        if instrument.get("status") != "Trading":
            continue

        if instrument.get("quoteCoin") != "USDT":
            continue

        base_coin = instrument.get("baseCoin", "")

        if base_coin in excluded_base_coins:
            continue

        ticker = ticker_map.get(symbol)

        if not ticker:
            continue

        try:
            turnover = float(
                ticker.get("turnover24h", 0)
            )

            last_price = float(
                ticker.get("lastPrice", 0)
            )

        except (ValueError, TypeError):
            continue

        if (
            turnover < MIN_TURNOVER_USDT or
            last_price <= 0
        ):
            continue

        eligible.append((
            symbol,
            turnover
        ))

    eligible.sort(
        key=lambda item: item[1],
        reverse=True
    )

    selected = eligible[:MAX_DEEP_SCAN]

    print(
        f"Eligible USDT markets: {len(eligible)}"
    )

    print(
        f"Markets selected for detailed analysis: {len(selected)}"
    )

    btc_candles = get_candles(
        "BTCUSDT",
        "240",
        CANDLE_LIMIT_4H
    )

    if len(btc_candles) < 550:
        raise RuntimeError(
            "Insufficient Bitcoin 4-hour history."
        )

    results = []

    for index, (symbol, turnover) in enumerate(
        selected,
        start=1
    ):
        print(
            f"Analysing {index}/{len(selected)}: {symbol}"
        )

        try:
            result = analyse_coin(
                symbol,
                turnover,
                btc_candles
            )

            if result:
                results.append(result)

        except Exception as error:
            print(
                f"Skipped {symbol}: {error}"
            )

    # Independent bullish coins rank ahead of resilient coins.
    results.sort(
        key=lambda item: (
            0 if item["category"].startswith("A:") else 1,
            -item["score"],
            -item["turnover"]
        )
    )

    report = build_report(
        results,
        len(eligible),
        len(selected)
    )

    print(report)

    send_telegram(report)

    print("Scan completed.")


if __name__ == "__main__":
    main()
