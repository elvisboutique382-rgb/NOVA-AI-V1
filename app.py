
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import sqlite3
import json
from datetime import datetime
from PIL import Image

# ==========================================
# NOVA AI TRADING V1
# DEMO-ONLY AUTONOMOUS TRADING SYSTEM
# ==========================================

st.set_page_config(
    page_title="NOVA AI Trading",
    page_icon="🤖",
    layout="wide"
)

DB = "nova_trading.db"
MIN_CONFIDENCE = 90
RISK_PERCENT = 0.25

ASSETS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "JPY=X",
    "AUD/USD": "AUDUSD=X",
    "Gold": "GC=F",
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "S&P 500": "^GSPC"
}

TIMEFRAMES = {
    "5 minutes": ("5m", "5d"),
    "15 minutes": ("15m", "5d"),
    "1 hour": ("1h", "730d"),
    "4 hours": ("1h", "730d"),
    "1 day": ("1d", "5y")
}


# ==========================================
# DATABASE
# ==========================================

def init_db():
    con = sqlite3.connect(DB)
    cur = con.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT,
        asset TEXT,
        direction TEXT,
        entry REAL,
        stop_loss REAL,
        take_profit REAL,
        risk_amount REAL,
        status TEXT,
        result REAL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS trader_ideas (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT,
        trader TEXT,
        asset TEXT,
        direction TEXT,
        timeframe TEXT,
        entry TEXT,
        stop_loss TEXT,
        target TEXT,
        source TEXT,
        reasoning TEXT
    )
    """)

    con.commit()
    con.close()


init_db()


# ==========================================
# MARKET DATA
# ==========================================

@st.cache_data(ttl=60)
def get_market_data(symbol, interval, period):
    try:
        df = yf.download(
            symbol,
            interval=interval,
            period=period,
            progress=False,
            auto_adjust=True
        )

        if df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.rename(columns=str.title)
        required = ["Open", "High", "Low", "Close", "Volume"]

        if not all(c in df.columns for c in required):
            return pd.DataFrame()

        df = df[required].dropna()
        return df

    except Exception:
        return pd.DataFrame()


# ==========================================
# TECHNICAL INDICATORS
# ==========================================

def analyse_market(df):
    data = df.copy()

    close = data["Close"]
    high = data["High"]
    low = data["Low"]

    data["EMA20"] = close.ewm(span=20).mean()
    data["EMA50"] = close.ewm(span=50).mean()
    data["EMA200"] = close.ewm(span=200).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()

    data["MACD"] = ema12 - ema26
    data["MACD_SIGNAL"] = data["MACD"].ewm(span=9).mean()

    data["BB_MIDDLE"] = close.rolling(20).mean()
    std = close.rolling(20).std()

    data["BB_UPPER"] = data["BB_MIDDLE"] + (2 * std)
    data["BB_LOWER"] = data["BB_MIDDLE"] - (2 * std)

    previous_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs()
    ], axis=1).max(axis=1)

    data["ATR"] = tr.rolling(14).mean()

    return data.dropna()


# ==========================================
# CANDLESTICK RECOGNITION
# ==========================================

def candle_analysis(df):
    current = df.iloc[-1]
    previous = df.iloc[-2]

    body = abs(current["Close"] - current["Open"])
    candle_range = max(
        current["High"] - current["Low"], 1e-10
    )

    lower_wick = (
        min(current["Open"], current["Close"])
        - current["Low"]
    )

    upper_wick = (
        current["High"]
        - max(current["Open"], current["Close"])
    )

    if lower_wick > body * 2 and upper_wick < body:
        return "Possible Hammer"

    if upper_wick > body * 2 and lower_wick < body:
        return "Possible Shooting Star"

    if (
        current["Close"] > current["Open"]
        and previous["Close"] < previous["Open"]
        and current["Close"] > previous["Open"]
        and current["Open"] < previous["Close"]
    ):
        return "Bullish Engulfing"

    if (
        current["Close"] < current["Open"]
        and previous["Close"] > previous["Open"]
        and current["Close"] < previous["Open"]
        and current["Open"] > previous["Close"]
    ):
        return "Bearish Engulfing"

    if body / candle_range < 0.1:
        return "Doji"

    return "No strong candle pattern"


# ==========================================
# MARKET STRUCTURE
# ==========================================

def market_structure(df):
    recent = df.tail(30)

    highs = recent["High"].tail(15)
    lows = recent["Low"].tail(15)

    earlier_high = highs.iloc[:7].max()
    later_high = highs.iloc[7:].max()

    earlier_low = lows.iloc[:7].min()
    later_low = lows.iloc[7:].min()

    if later_high > earlier_high and later_low > earlier_low:
        return "Higher highs and higher lows"

    if later_high < earlier_high and later_low < earlier_low:
        return "Lower highs and lower lows"

    return "Possible consolidation"


def support_resistance(df):
    recent = df.tail(50)
    return (
        float(recent["Low"].min()),
        float(recent["High"].max())
    )


# ==========================================
# DECISION ENGINE
# ==========================================

def decision_engine(df):
    last = df.iloc[-1]
    score_buy = 0
    score_sell = 0

    if last["EMA20"] > last["EMA50"]:
        score_buy += 20
    elif last["EMA20"] < last["EMA50"]:
        score_sell += 20

    if last["Close"] > last["EMA200"]:
        score_buy += 15
    elif last["Close"] < last["EMA200"]:
        score_sell += 15

    if last["RSI"] > 50 and last["RSI"] < 70:
        score_buy += 15
    elif last["RSI"] < 50 and last["RSI"] > 30:
        score_sell += 15

    if last["MACD"] > last["MACD_SIGNAL"]:
        score_buy += 20
    elif last["MACD"] < last["MACD_SIGNAL"]:
        score_sell += 20

    if last["Close"] > last["BB_MIDDLE"]:
        score_buy += 10
    elif last["Close"] < last["BB_MIDDLE"]:
        score_sell += 10

    candle = candle_analysis(df)

    if candle in ["Hammer", "Possible Hammer", "Bullish Engulfing"]:
        score_buy += 10

    if candle in ["Shooting Star", "Possible Shooting Star", "Bearish Engulfing"]:
        score_sell += 10

    if score_buy > score_sell:
        direction = "BUY"
        confidence = score_buy
    elif score_sell > score_buy:
        direction = "SELL"
        confidence = score_sell
    else:
        direction = "NO TRADE"
        confidence = 0

    # A confidence score is an evidence score,
    # NOT a probability of winning.

    if confidence < MIN_CONFIDENCE:
        direction = "NO TRADE"

    return direction, confidence, score_buy, score_sell


# ==========================================
# CHART
# ==========================================

def create_chart(df, asset):
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price"
    ))

    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["EMA20"],
        name="EMA 20"
    ))

    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["EMA50"],
        name="EMA 50"
    ))

    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["EMA200"],
        name="EMA 200"
    ))

    fig.update_layout(
        title=f"{asset} Market Chart",
        xaxis_title="Time",
        yaxis_title="Price",
        template="plotly_dark",
        height=550,
        xaxis_rangeslider_visible=False
    )

    return fig


# ==========================================
# MULTI-TIMEFRAME ANALYSIS
# ==========================================

def get_multi_timeframe(symbol):
    results = {}

    for name, settings in [
        ("15m", ("15m", "5d")),
        ("1h", ("1h", "30d")),
        ("1d", ("1d", "1y"))
    ]:
        raw = get_market_data(symbol, *settings)

        if len(raw) < 210:
            results[name] = "Insufficient data"
            continue

        analysed = analyse_market(raw)

        if analysed.empty:
            results[name] = "Insufficient data"
            continue

        direction, confidence, _, _ = decision_engine(analysed)
        results[name] = direction

    return results


# ==========================================
# DEMO EXECUTION
# ==========================================

def open_demo_trade(asset, direction, price, atr, balance):
    if direction not in ["BUY", "SELL"]:
        return False

    if not np.isfinite(atr) or atr <= 0:
        return False

    risk_amount = balance * (RISK_PERCENT / 100)

    # ATR-based stop distance
    distance = 2 * atr

    if direction == "BUY":
        stop = price - distance
        target = price + (distance * 2)
    else:
        stop = price + distance
        target = price - (distance * 2)

    con = sqlite3.connect(DB)
    cur = con.cursor()

    cur.execute("""
        INSERT INTO trades
        (date, asset, direction, entry, stop_loss,
         take_profit, risk_amount, status, result)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        asset,
        direction,
        float(price),
        float(stop),
        float(target),
        float(risk_amount),
        "OPEN",
        0
    ))

    con.commit()
    con.close()

    return True


def update_demo_trades():
    con = sqlite3.connect(DB)
    trades = pd.read_sql_query(
        "SELECT * FROM trades WHERE status='OPEN'",
        con
    )

    for _, trade in trades.iterrows():
        symbol = ASSETS.get(trade["asset"])

        if not symbol:
            continue

        data = get_market_data(symbol, "5m", "5d")

        if data.empty:
            continue

        price = float(data["Close"].iloc[-1])
        entry = trade["entry"]
        risk = trade["risk_amount"]

        direction = trade["direction"]
        stop = trade["stop_loss"]
        target = trade["take_profit"]

        result = None

        if direction == "BUY":
            if price <= stop:
                result = -risk
            elif price >= target:
                result = risk * 2

        elif direction == "SELL":
            if price >= stop:
                result = -risk
            elif price <= target:
                result = risk * 2

        if result is not None:
            con.execute("""
                UPDATE trades
                SET status='CLOSED', result=?
                WHERE id=?
            """, (result, int(trade["id"])))

    con.commit()
    con.close()


# ==========================================
# TOP TRADER RESEARCH
# ==========================================

def save_trader_idea(
    trader, asset, direction, timeframe,
    entry, stop, target, source, reasoning
):
    con = sqlite3.connect(DB)

    con.execute("""
        INSERT INTO trader_ideas
        (date, trader, asset, direction, timeframe,
         entry, stop_loss, target, source, reasoning)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        trader,
        asset,
        direction,
        timeframe,
        entry,
        stop,
        target,
        source,
        reasoning
    ))

    con.commit()
    con.close()


# ==========================================
# USER INTERFACE
# ==========================================

st.title("🤖 NOVA AI TRADING")
st.caption("Autonomous Trading Intelligence | Version 1 | Demo Only")

st.sidebar.title("NOVA CONTROL CENTER")

page = st.sidebar.radio(
    "Navigation",
    [
        "Market Intelligence",
        "Top Trader Intelligence",
        "Autonomous Demo Trading",
        "Trade Journal",
        "Risk Management"
    ]
)

st.sidebar.success("DEMO MODE ACTIVE")
st.sidebar.metric("Minimum Evidence Score", "90%")
st.sidebar.metric("Risk Per Trade", "0.25%")

# ==========================================
# MARKET INTELLIGENCE
# ==========================================

if page == "Market Intelligence":

    st.header("📊 Market Intelligence")

    asset = st.selectbox("Select market", list(ASSETS.keys()))

    timeframe = st.selectbox(
        "Select timeframe",
        list(TIMEFRAMES.keys())
    )

    interval, period = TIMEFRAMES[timeframe]

    if timeframe == "4 hours":
        interval = "1h"

    with st.spinner("Studying market prices..."):
        raw = get_market_data(ASSETS[asset], interval, period)

    if len(raw) < 210:
        st.warning(
            "Not enough market data for complete analysis. "
            "Try another timeframe or asset."
        )

    else:
        df = analyse_market(raw)

        direction, confidence, buy, sell = decision_engine(df)

        last = df.iloc[-1]
        support, resistance = support_resistance(df)

        price = float(last["Close"])

        if price > float(df["Close"].iloc[-2]):
            movement = "RISING"
        elif price < float(df["Close"].iloc[-2]):
            movement = "FALLING"
        else:
            movement = "UNCHANGED"

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Current Price", f"{price:.5f}")
        c2.metric("Price Movement", movement)
        c3.metric("RSI", f"{last['RSI']:.2f}")
        c4.metric("ATR", f"{last['ATR']:.5f}")

        st.plotly_chart(
            create_chart(df, asset),
            use_container_width=True
        )

        st.subheader("NOVA's Analysis")

        st.metric("Market Direction", direction)
        st.progress(confidence / 100)
        st.write(f"Evidence score: {confidence}/100")

        st.write(f"BUY evidence: {buy}/100")
        st.write(f"SELL evidence: {sell}/100")

        st.write(f"Candlestick: {candle_analysis(df)}")
        st.write(f"Market structure: {market_structure(df)}")

        st.write(f"Support: {support:.5f}")
        st.write(f"Resistance: {resistance:.5f}")

        st.write(f"EMA20: {last['EMA20']:.5f}")
        st.write(f"EMA50: {last['EMA50']:.5f}")
        st.write(f"EMA200: {last['EMA200']:.5f}")

        st.write(f"MACD: {last['MACD']:.5f}")
        st.write(f"Bollinger upper: {last['BB_UPPER']:.5f}")
        st.write(f"Bollinger lower: {last['BB_LOWER']:.5f}")

        st.caption(
            "Evidence score is not a calibrated win probability. "
            "Market data may be delayed."
        )

        st.subheader("Multiple Timeframe Analysis")

        mtf = get_multi_timeframe(ASSETS[asset])

        for tf, result in mtf.items():
            st.write(f"**{tf}:** {result}")


# ==========================================
# TOP TRADER INTELLIGENCE
# ==========================================

elif page == "Top Trader Intelligence":

    st.header("🏆 Top Trader Chart Intelligence")

    st.write(
        "Record and compare publicly accessible trader ideas, "
        "strategies and chart analysis."
    )

    st.subheader("Upload a trader's chart")

    uploaded = st.file_uploader(
        "Upload chart screenshot",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded:
        image = Image.open(uploaded)
        st.image(image, caption="Trader's uploaded chart")

        st.info(
            "Record the trader's interpretation below. "
            "Automatic screenshot interpretation requires a "
            "separately configured vision AI service."
        )

    st.subheader("Record a trader's analysis")

    with st.form("trader_form"):

        trader = st.text_input("Trader name")
        asset = st.selectbox("Asset", list(ASSETS.keys()))

        direction = st.selectbox(
            "Trader's direction",
            ["BUY", "SELL", "NEUTRAL"]
        )

        timeframe = st.selectbox(
            "Timeframe",
            ["5m", "15m", "1h", "4h", "1d"]
        )

        entry = st.text_input("Entry price")
        stop = st.text_input("Stop loss")
        target = st.text_input("Take profit")

        source = st.text_input("Public chart or idea URL")
        reasoning = st.text_area("Trader's explanation")

        submitted = st.form_submit_button("Save Trader Analysis")

        if submitted and trader and source:
            save_trader_idea(
                trader, asset, direction, timeframe,
                entry, stop, target, source, reasoning
            )
            st.success("Trader analysis saved.")

    st.subheader("Compare trader opinions")

    con = sqlite3.connect(DB)

    ideas = pd.read_sql_query(
        "SELECT * FROM trader_ideas ORDER BY id DESC",
        con
    )

    con.close()

    if not ideas.empty:

        st.dataframe(
            ideas,
            use_container_width=True
        )

        selected_asset = st.selectbox(
            "Compare opinions for",
            list(ASSETS.keys()),
            key="compare_asset"
        )

        comparison = ideas[ideas["asset"] == selected_asset]

        if not comparison.empty:
            counts = comparison["direction"].value_counts()

            st.write("Trader opinion totals")
            st.bar_chart(counts)

            st.write(
                "These opinions are not independent verified "
                "signals or proof of trader profitability."
            )
        else:
            st.info("No recorded ideas for this market yet.")

    else:
        st.info("No trader ideas recorded yet.")


# ==========================================
# AUTONOMOUS DEMO TRADING
# ==========================================

elif page == "Autonomous Demo Trading":

    st.header("⚙️ Autonomous Demo Execution")

    st.warning(
        "SIMULATION ONLY. No real orders or real money."
    )

    asset = st.selectbox(
        "Choose trading asset",
        list(ASSETS.keys()),
        key="demo_asset"
    )

    balance = st.number_input(
        "Simulated account balance",
        min_value=100.0,
        value=10000.0
    )

    st.write(f"Risk per trade: {RISK_PERCENT}%")
    st.write(f"Maximum simulated risk: ₦{balance * RISK_PERCENT / 100:,.2f}")

    if st.button("RUN NOVA AUTONOMOUS ANALYSIS"):

        raw = get_market_data(
            ASSETS[asset], "1h", "730d"
        )

        if len(raw) < 210:
            st.error("Insufficient market data.")
        else:
            df = analyse_market(raw)

            direction, confidence, _, _ = decision_engine(df)

            if direction == "NO TRADE":
                st.warning(
                    f"NOVA declined to trade. Evidence score: {confidence}"
                )

            else:
                last = df.iloc[-1]

                success = open_demo_trade(
                    asset,
                    direction,
                    float(last["Close"]),
                    float(last["ATR"]),
                    balance
                )

                if success:
                    st.success(
                        f"Simulated {direction} trade opened!"
                    )

                    st.write(f"Entry: {last['Close']}")
                    st.write(f"Evidence score: {confidence}/100")

    if st.button("UPDATE OPEN DEMO TRADES"):
        update_demo_trades()
        st.success("Demo trade monitoring completed.")


# ==========================================
# TRADE JOURNAL
# ==========================================

elif page == "Trade Journal":

    st.header("📒 NOVA Trade Journal")

    update_demo_trades()

    con = sqlite3.connect(DB)

    trades = pd.read_sql_query(
        "SELECT * FROM trades ORDER BY id DESC",
        con
    )

    con.close()

    if trades.empty:
        st.info("No trades recorded yet.")

    else:
        st.dataframe(trades, use_container_width=True)

        closed = trades[trades["status"] == "CLOSED"]

        if not closed.empty:
            wins = (closed["result"] > 0).sum()
            losses = (closed["result"] < 0).sum()

            total = wins + losses
            win_rate = wins / total * 100 if total else 0

            st.metric("Closed trades", total)
            st.metric("Wins", wins)
            st.metric("Losses", losses)
            st.metric("Recorded win rate", f"{win_rate:.2f}%")
            st.metric("Net simulated result", f"{closed['result'].sum():.2f}")


# ==========================================
# RISK MANAGEMENT
# ==========================================

elif page == "Risk Management":

    st.header("🛡️ NOVA Safety Controls")

    st.write("Minimum evidence score: 90/100")
    st.write("Simulated risk per trade: 0.25%")
    st.write("Trading mode: DEMO ONLY")

    st.info(
        "The system does not send real orders, "
        "use leverage or connect to a live brokerage account."
    )

    st.write("Risk is calculated from simulated account balance.")

    st.subheader("Safety rules")

    st.write("- No trade below the evidence threshold.")
    st.write("- No trade with invalid market data.")
    st.write("- No trade without a valid ATR.")
    st.write("- Stop-loss and take-profit are required.")
    st.write("- All trades are recorded in SQLite.")

    st.success("Demo safety controls loaded.")

st.divider()

st.caption(
    "NOVA AI Trading V1 | Educational software | "
    "Demo trading only | Not financial advice"
)
