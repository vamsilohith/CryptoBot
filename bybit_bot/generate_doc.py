"""Generate SkillOye Trade Bot — full technical documentation PDF."""
import os, sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, KeepTogether
)
from reportlab.platypus.flowables import Flowable

OUT = os.path.join(os.path.dirname(__file__), "SkillOye_TradeBot_Documentation.pdf")

# ── palette ───────────────────────────────────────────────────────────────────
NAVY   = colors.HexColor("#0D1B2A")
TEAL   = colors.HexColor("#0E7C7B")
GOLD   = colors.HexColor("#E8A838")
LGRAY  = colors.HexColor("#F4F6F8")
MGRAY  = colors.HexColor("#8A9BB0")
WHITE  = colors.white
GREEN  = colors.HexColor("#1DB954")
RED    = colors.HexColor("#E74C3C")
DKGRAY = colors.HexColor("#2C3E50")

styles = getSampleStyleSheet()

def S(name, **kw):
    base = styles[name]
    return ParagraphStyle(name + str(id(kw)), parent=base, **kw)

H1 = S("Heading1", fontSize=22, textColor=NAVY, spaceAfter=8, spaceBefore=18,
        fontName="Helvetica-Bold", borderPad=4)
H2 = S("Heading2", fontSize=15, textColor=TEAL, spaceAfter=6, spaceBefore=14,
        fontName="Helvetica-Bold")
H3 = S("Heading3", fontSize=12, textColor=DKGRAY, spaceAfter=4, spaceBefore=10,
        fontName="Helvetica-Bold")
BODY = S("Normal", fontSize=9.5, leading=15, textColor=DKGRAY,
         alignment=TA_JUSTIFY, spaceAfter=5)
MONO = S("Code", fontSize=8.2, leading=13, fontName="Courier",
         textColor=NAVY, backColor=LGRAY, borderPad=5, spaceAfter=4)
CAPTION = S("Normal", fontSize=8, textColor=MGRAY, alignment=TA_CENTER, spaceAfter=6)
BULLET = S("Normal", fontSize=9.5, leading=15, textColor=DKGRAY,
           leftIndent=14, spaceAfter=3, bulletIndent=4)

def p(text, style=BODY): return Paragraph(text, style)
def h1(t): return Paragraph(t, H1)
def h2(t): return Paragraph(t, H2)
def h3(t): return Paragraph(t, H3)
def sp(n=0.3): return Spacer(1, n*cm)
def hr(): return HRFlowable(width="100%", thickness=1, color=TEAL, spaceAfter=8)
def hr_thin(): return HRFlowable(width="100%", thickness=0.5, color=MGRAY, spaceAfter=6)
def mono(t): return Paragraph(t.replace(" ", "&nbsp;").replace("\n", "<br/>"), MONO)
def bullet(items):
    return [Paragraph(f"<bullet>&bull;</bullet> {i}", BULLET) for i in items]

class ColorBox(Flowable):
    def __init__(self, text, bg=TEAL, fg=WHITE, w=None, h=1.1*cm):
        self.text = text; self.bg = bg; self.fg = fg
        self.w = w; self.h = h
    def wrap(self, aw, ah):
        self.aw = aw
        return aw, self.h
    def draw(self):
        w = self.w or self.aw
        self.canv.setFillColor(self.bg)
        self.canv.roundRect(0, 0, w, self.h, 5, fill=1, stroke=0)
        self.canv.setFillColor(self.fg)
        self.canv.setFont("Helvetica-Bold", 11)
        self.canv.drawCentredString(w/2, self.h/2 - 4, self.text)

def tbl(data, col_widths, header_bg=NAVY, stripe=LGRAY, row_height=None):
    style = [
        ("BACKGROUND",  (0,0), (-1,0), header_bg),
        ("TEXTCOLOR",   (0,0), (-1,0), WHITE),
        ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,0), 8.5),
        ("ALIGN",       (0,0), (-1,0), "CENTER"),
        ("BOTTOMPADDING",(0,0),(-1,0), 7),
        ("TOPPADDING",  (0,0), (-1,0), 7),
        ("FONTNAME",    (0,1), (-1,-1),"Helvetica"),
        ("FONTSIZE",    (0,1), (-1,-1), 8),
        ("ALIGN",       (0,1), (0,-1), "LEFT"),
        ("ALIGN",       (1,1), (-1,-1),"CENTER"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, stripe]),
        ("GRID",        (0,0), (-1,-1), 0.4, colors.HexColor("#D0D7E0")),
        ("BOTTOMPADDING",(0,1),(-1,-1), 5),
        ("TOPPADDING",  (0,1), (-1,-1), 5),
        ("LEFTPADDING", (0,0), (-1,-1), 6),
        ("RIGHTPADDING",(0,0), (-1,-1), 6),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
    ]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle(style))
    return t


# ── build content ─────────────────────────────────────────────────────────────

def build():
    doc = SimpleDocTemplate(
        OUT, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2.2*cm, bottomMargin=2.2*cm,
        title="SkillOye Trade Bot — Technical Documentation",
        author="SkillOye",
    )

    story = []

    # ── COVER ─────────────────────────────────────────────────────────────────
    story += [
        sp(3),
        ColorBox("SkillOye Trade Bot", bg=NAVY, fg=WHITE, h=1.8*cm),
        sp(0.5),
        ColorBox("Technical Documentation", bg=TEAL, fg=WHITE, h=1.1*cm),
        sp(0.8),
        p("Drift Protocol Perpetual Futures · ML-Driven Scalping Bot", S("Normal",
          fontSize=12, textColor=MGRAY, alignment=TA_CENTER)),
        sp(0.4),
        p("Version 5  ·  Feature-complete build", S("Normal",
          fontSize=10, textColor=MGRAY, alignment=TA_CENTER)),
        sp(4),
        hr(),
        p("This document covers the complete system design, data pipeline, "
          "mathematical models, position management logic, and fee economics. "
          "Intended audience: developers extending the bot and traders evaluating "
          "its edge.", S("Normal", fontSize=10, textColor=DKGRAY, alignment=TA_CENTER)),
        sp(0.5),
        hr(),
        PageBreak(),
    ]

    # ── 1. SYSTEM OVERVIEW ────────────────────────────────────────────────────
    story += [
        h1("1. System Overview"),
        hr(),
        p("SkillOye is a fully-automated cryptocurrency scalping bot that trades "
          "<b>Drift Protocol perpetual futures on Solana</b>. It discovers which "
          "coins are trending, trains a fresh ML model per symbol, and then "
          "continuously predicts the next 1-minute bar's direction to open LONG or "
          "SHORT positions with tight risk controls."),
        sp(),

        h2("1.1  High-Level Flow"),
        p("The bot executes the following pipeline every time it starts and then "
          "runs the inner trading loop continuously:"),
        sp(0.2),
    ]

    flow_data = [
        ["Step", "Module", "What it does", "Frequency"],
        ["1 · Discovery", "discovery.py", "CoinGecko → score top movers → filter to Drift-listed perps", "Every 3 h"],
        ["2 · History", "history.py", "Download 30 days of 1-minute OHLCV from Kraken/GeckoTerminal", "Once per new symbol"],
        ["3 · Training", "ml_scorer.py", "Fit LONG + SHORT logistic regression; cache weights to JSON", "Once per new symbol"],
        ["4 · Live Feed", "data_feed.py", "Poll Kraken every 30 s (bars) + 1 s (tick price)", "Continuous"],
        ["5 · Signal", "main.py", "Compute 24 features → predict → open/close on threshold", "Every new bar (~1 min)"],
        ["6 · Execution", "executor.py", "Paper-simulate or live Drift SDK order + balance tracking", "On signal"],
        ["7 · Dashboard", "dashboard_server.py", "Flask REST API on :8080 · real-time equity, trades, logs", "Continuous"],
        ["8 · Re-discovery", "main.py", "Repeat step 1–3 for changed watchlist every 3 hours", "Every 3 h"],
    ]
    story.append(tbl(flow_data, [2.5*cm, 3.2*cm, 7.8*cm, 2.6*cm]))
    story.append(sp())

    h2_arch = h2("1.2  Architecture Diagram")
    story.append(h2_arch)
    arch_txt = (
        "CoinGecko API ──► discovery.py ──► symbol list\n"
        "                                      │\n"
        "Kraken / GeckoTerminal ◄──────── history.py (30-day OHLCV CSV)\n"
        "                                      │\n"
        "                              ml_scorer.py (train LONG + SHORT)\n"
        "                                      │\n"
        "                              weights/*.json (cached per symbol)\n"
        "                                      │\n"
        "Kraken 1s tick ─────────────► data_feed.py (live bar buffer)\n"
        "Kraken 30s bar ─────────────►      │\n"
        "                              main.py (predict → open/close)\n"
        "                                      │\n"
        "                              executor.py (paper / Drift SDK)\n"
        "                                      │\n"
        "                         dashboard_server.py (:8080)"
    )
    story.append(mono(arch_txt))
    story.append(PageBreak())

    # ── 2. MODULES ────────────────────────────────────────────────────────────
    story += [h1("2. Module Reference"), hr()]

    mods = [
        ("config.py", "Environment configuration",
         "Reads .env file, exposes all tuneable constants as Python attributes. "
         "Supports override via environment variables so .env defaults never "
         "break production runs."),
        ("discovery.py", "Trending symbol discovery",
         "Calls CoinGecko /coins/markets sorted by volume. Scores each coin as "
         "<b>score = |change_24h%| × log₁₀(volume_USD)</b>. "
         "Returns top-N after filtering stablecoins and symbols not listed on Drift."),
        ("history.py", "Historical OHLCV download",
         "Downloads 30 days of 1-minute candles from Kraken (preferred) or "
         "GeckoTerminal (Solana native tokens). Saves as CSV in data/. "
         "Re-downloads only if file is stale."),
        ("indicators.py", "Technical indicators (no dependencies)",
         "Pure-Python functions: EMA, RSI (Wilder), MACD, Bollinger Bands, "
         "Stochastic RSI, ATR, Momentum, plus 4 candlestick anatomy functions "
         "(upper/lower wick ratio, body position, volume ratio). "
         "Zero external library dependencies."),
        ("ml_scorer.py", "ML model training & inference",
         "Computes 24 features per bar, builds path-dependent labels, trains "
         "a logistic regression with L2 regularisation and Platt calibration, "
         "evaluates AUC-ROC on a held-out test set. Caches weights to JSON "
         "and reloads on next start (FEAT_VERSION invalidates stale caches)."),
        ("data_feed.py", "Live price feed (two-thread)",
         "Thread 1 (bar loop, 30 s): polls Kraken OHLC, detects new bars, "
         "appends to per-symbol deque of 300 candles. "
         "Thread 2 (tick loop, 1 s): polls Kraken Ticker for sub-bar price "
         "updates used for SL/TP/trail monitoring."),
        ("executor.py", "Order execution (paper + live)",
         "Paper mode: simulates fills locally, tracks balance in memory. "
         "Live mode: uses driftpy SDK to submit market orders to Drift Protocol "
         "on Solana mainnet. Fee = 0.06% taker per leg = 0.12% round-trip."),
        ("main.py", "Main orchestration loop",
         "Starts discovery → training → live feed → trading loop. "
         "Manages position lifecycle (open, monitor, close). "
         "Applies per-symbol ML thresholds and cooldown windows."),
        ("dashboard_server.py", "REST API + web dashboard",
         "Flask server on port 8080. Endpoints: /api/state, /api/trades, "
         "/api/logs. Serves HTML dashboard with equity chart, open positions, "
         "and trade log. Supports bot control (start / pause / stop / restart)."),
        ("drift_markets.py", "Drift perp market registry",
         "Hard-coded dict of every supported symbol with Drift market_index, "
         "Kraken pair, GeckoTerminal pool address, and per-symbol TP/SL/horizon "
         "tuning values. Single source of truth for market metadata."),
        ("backtest.py", "Offline strategy backtester",
         "Replays 3 h of historical data bar-by-bar through the same signal + "
         "execution logic as live trading. Reports per-symbol WR, P&L, AUC, "
         "and close-reason breakdown. Used to validate parameter changes before "
         "restarting the live bot."),
    ]

    for mod, title, desc in mods:
        story += [
            h3(f"{mod}  —  {title}"),
            p(desc),
            sp(0.15),
        ]

    story.append(PageBreak())

    # ── 3. ML PIPELINE ────────────────────────────────────────────────────────
    story += [h1("3. Machine Learning Pipeline"), hr()]

    story += [
        h2("3.1  Feature Engineering  (24 features, FEAT_VERSION = 5)"),
        p("Every bar is converted to a 24-dimensional feature vector. "
          "Features are grouped into four families:"),
        sp(0.2),
    ]

    feat_data = [
        ["#", "Name", "Formula / Source", "What it captures"],
        ["1", "rsi", "Wilder RSI(14) on close", "Overbought / oversold momentum"],
        ["2", "macd_line", "EMA(12) − EMA(26)", "Medium-term trend direction"],
        ["3", "histogram", "MACD − Signal(9)", "Momentum acceleration / deceleration"],
        ["4", "bb_pos", "(close − BB_lower) / BB_width, period=20", "Price position within volatility band"],
        ["5", "stoch", "StochRSI(14): RSI rank in its own 14-bar window", "Overbought / oversold oscillator"],
        ["6", "body_ratio", "(close − open) / (high − low + ε)", "Signed body size; +1=full bull, −1=full bear"],
        ["7", "ema_spread", "(EMA5 − EMA21) / close × 100", "Short-vs-medium EMA spread (%)"],
        ["8", "rsi_roc", "RSI[i] − RSI[i−5]", "Rate-of-change of RSI momentum"],
        ["9", "htf_spread", "(EMA5_15m − EMA21_15m) / close × 100", "Higher-timeframe (15 m) trend spread"],
        ["10", "mom3", "(close[i] − close[i−3]) / close[i−3] × 100", "3-bar price momentum (%)"],
        ["11", "bb_breakout", "(close − BB_upper) / half_band  or  0  or  negative", "Signed Bollinger breakout magnitude"],
        ["12", "ret_1", "(close[i] − close[i−1]) / close[i−1] × 100", "1-bar return"],
        ["13", "ret_5", "(close[i] − close[i−5]) / close[i−5] × 100", "5-bar return"],
        ["14", "ret_10", "(close[i] − close[i−10]) / close[i−10] × 100", "10-bar return"],
        ["15", "arima_res", "AR(2) forecast residual / σ(returns)", "Structural deviation from short-memory model"],
        ["16", "upper_wick", "(high − max(open,close)) / range", "Seller rejection (Shooting Star, Gravestone)"],
        ["17", "lower_wick", "(min(open,close) − low) / range", "Buyer rejection (Hammer, Dragonfly Doji)"],
        ["18", "body_pos", "(close − low) / range", "Where close sits in bar range [0=bottom,1=top]"],
        ["19", "engulfing", "+1 bull engulf / −1 bear engulf / 0", "Current body fully covers prior opposite body"],
        ["20", "hammer_star", "+1 hammer / −1 shooting star / 0", "Wick-dominated reversal; body in extreme 1/3"],
        ["21", "vol_ratio", "volume[i] / mean(volume[i−20:i]), clamp [0,5]", "Volume spike vs rolling baseline"],
        ["22", "marubozu", "+1 bull body>85% range / −1 bear / 0", "Pure momentum candle, near-zero wicks"],
        ["23", "c_pattern", "+1 lower_wick>50% / −1 upper_wick>50% / 0", "Composite wick rejection (Handbook Vol.8)"],
        ["24", "inside_bar", "+1 inside+bull / −1 inside+bear / 0", "Range inside prior bar → consolidation"],
    ]
    story.append(tbl(feat_data, [0.6*cm, 2.2*cm, 5.8*cm, 5.4*cm]))
    story.append(sp())

    story += [
        h2("3.2  Z-Score Normalisation"),
        p("Before training and inference the feature matrix is standardised "
          "using training-set statistics (μ, σ) computed once and stored in "
          "the weight file:"),
        mono("X_normalised[i,j] = (X[i,j] − μ[j]) / (σ[j] + 1e-8)"),
        p("The same μ, σ are reused for SHORT model training (shared with LONG) "
          "so both models operate on an identical feature space."),
        sp(),

        h2("3.3  Path-Dependent Labels"),
        p("Labels mirror the actual trade outcome exactly, making them "
          "consistent with the executor's SL/TP logic:"),
        sp(0.2),
    ]

    label_data = [
        ["Direction", "Label y = 1 when…", "Label y = 0 when…", "Unlabelled (y = −1)"],
        ["LONG", "high[j] ≥ entry × (1 + TP%) within horizon bars", "low[j] ≤ entry × (1 − SL%) before TP hit", "Neither condition met before horizon"],
        ["SHORT", "low[j] ≤ entry × (1 − TP%) within horizon bars", "high[j] ≥ entry × (1 + SL%) before TP hit", "Neither condition met before horizon"],
    ]
    story.append(tbl(label_data, [2*cm, 5.5*cm, 5.5*cm, 3.3*cm]))
    story.append(sp())

    story += [
        p("Unlabelled bars (y = −1) are excluded from training and evaluation. "
          "This prevents the model from learning on ambiguous outcomes."),
        sp(),

        h2("3.4  Logistic Regression with L2 Regularisation"),
        p("The model is a standard binary logistic regression with bias term:"),
        mono("P(y=1 | x) = σ(w₀ + w · x_normalised)"),
        mono("σ(z) = 1 / (1 + e^−z)"),
        p("Training uses mini-batch gradient descent (full-batch in practice "
          "since datasets are small) with L2 regularisation to prevent "
          "overfitting on the 70% training split:"),
        mono("Loss = −(1/n) Σ [y log p + (1−y) log(1−p)]  +  λ||w||²"),
        mono("grad_w = (1/n) Xᵀ(p − y)  +  2λw       (bias term not regularised)"),
        mono("w ← w − α · grad_w          α=0.10, λ=0.01, 400 epochs"),
        sp(),

        h2("3.5  Platt Scaling (Probability Calibration)"),
        p("Raw sigmoid outputs are not well-calibrated probabilities. "
          "Platt scaling fits a 1D logistic regression on the calibration "
          "set (last 10% of training data) to remap logits to true probabilities:"),
        mono("logit_raw = log(p_raw / (1 − p_raw + 1e-10))"),
        mono("p_cal = σ(a · logit_raw + b)"),
        p("Parameters a, b are learned with 500 iterations of gradient descent "
          "on the calibration set. After calibration, p_cal = 0.65 means the "
          "model genuinely believes there is a 65% chance of a win — the threshold "
          "is applied to these calibrated probabilities."),
        sp(),

        h2("3.6  Model Quality Gates"),
        p("Before a direction is enabled for live trading, two conditions must hold "
          "on the held-out test set (last 30% of history):"),
    ]
    story += bullet([
        "<b>AUC-ROC > 0.52</b>  — model ranks wins above losses better than random",
        "<b>base_wr > 1%</b>  — at least some winning labels exist in training data",
    ])
    story += [
        p("If either condition fails, that direction (LONG or SHORT) is silently "
          "disabled. A symbol where both directions fail is dropped from the watchlist."),
        sp(),

        h2("3.7  Weight Caching and Version Control"),
        p("Trained weights are serialised to "
          "<font face='Courier'>data/weights/{SYMBOL}_lr_weights.json</font>. "
          "The file embeds <b>FEAT_VERSION = 5</b>. On bot start, if the cached "
          "version does not match the current FEAT_VERSION, the cache is ignored "
          "and the model retrains from scratch. This prevents shape-mismatch errors "
          "after adding or removing features."),
        PageBreak(),
    ]

    # ── 4. POSITION MANAGEMENT ────────────────────────────────────────────────
    story += [h1("4. Position Management & Exit Logic"), hr()]

    story += [
        h2("4.1  Entry Conditions"),
        p("On every new 1-minute bar, for each watched symbol the bot:"),
    ]
    story += bullet([
        "Checks no position is already open for that symbol",
        "Checks total open positions < MAX_CONCURRENT (default 5)",
        "Checks symbol is not in cooldown (90 s after any exit)",
        "Calls <b>ml_scorer.predict()</b> → {long: p_l, short: p_s}",
        "If <b>p_l ≥ threshold AND LONG model enabled</b> → open LONG",
        "Else if <b>p_s ≥ threshold AND SHORT model enabled</b> → open SHORT",
    ])
    story += [
        sp(),
        p("Per-symbol thresholds override the global ML_THRESHOLD (0.55):"),
        sp(0.2),
    ]
    thr_data = [
        ["Symbol", "Threshold", "Reason"],
        ["BTC", "0.40", "Raised from 0.13 — 0.13 caused too many low-confidence LONGs"],
        ["ETH", "0.40", "Low base_wr pattern; 0.40 gives ~4 signals per 180 bars"],
        ["SOL", "0.72", "Over-trades at default; raised to suppress noise"],
        ["XRP / DOGE / others", "0.55 (global)", "Default ML_THRESHOLD from config"],
    ]
    story.append(tbl(thr_data, [3*cm, 2.5*cm, 10.8*cm]))
    story.append(sp())

    story += [
        h2("4.2  Trade Sizing"),
        mono("size = balance × TRADE_PCT   (default TRADE_PCT = 0.20, i.e. 20% per trade)"),
        mono("size = max(size, MIN_TRADE_USDC)   (floor = $5 USDC)"),
        mono("size = min(size, balance × 0.95)   (cap at 95% of balance)"),
        p("With $1,000 starting capital and 20% sizing, the first trade is $200. "
          "As balance changes, subsequent trade sizes scale proportionally, "
          "so a losing streak naturally reduces risk."),
        sp(),

        h2("4.3  Exit Logic (Priority Order)"),
        p("Every 100 ms the bot evaluates all open positions in this order:"),
        sp(0.2),
    ]

    exit_data = [
        ["Priority", "Exit Type", "Condition", "Cooldown after"],
        ["1 — Hardest", "Stop-Loss (SL)", "LONG: current ≤ entry × (1 − SL%) | SHORT: current ≥ entry × (1 + SL%)", "90 s"],
        ["2", "Profit Trail (TRAIL)", "Gross P&L ≥ BREAKEVEN_PCT (0.14%) AND price pulls back PROFIT_TRAIL (0.08%) from peak", "90 s"],
        ["3 — Softest", "Time-Stop (TIME)", "Elapsed ≥ MAX_HOLD_MINUTES (15 min) AND gross P&L ≤ 0", "90 s"],
    ]
    story.append(tbl(exit_data, [2.5*cm, 3*cm, 7.3*cm, 2.5*cm]))
    story.append(sp())

    story += [
        p("<b>Note:</b> TIME-stop deliberately does not kill a profitable position. "
          "A position that remains above 0% P&L after 15 minutes stays open until "
          "either TRAIL or SL fires. This was observed producing exits at 20–25 "
          "minutes on trending moves."),
        sp(),

        h2("4.4  Profit-Trail Mathematics"),
        p("Once gross P&L exceeds the break-even threshold (0.14%), the bot "
          "tracks a running <i>peak price</i> and exits when the price "
          "reverses more than PROFIT_TRAIL_PCT from the peak:"),
        mono("peak ← max(peak, current_price)       [LONG; min for SHORT]"),
        mono("trail_price = peak × (1 − 0.08/100)   [LONG: 0.08% below peak]"),
        mono("EXIT if current_price ≤ trail_price"),
        p("For the trail to fire, the peak must have been at least "
          "<b>0.22% above entry</b> (proof: BREAKEVEN=0.14% constraint on current "
          "combined with TRAIL=0.08% constraint on peak). "
          "Therefore every TRAIL exit has a minimum gross P&L of 0.14% → "
          "minimum <b>net P&L of +0.02%</b> (after 0.12% round-trip fee)."),
        PageBreak(),
    ]

    # ── 5. FEE ECONOMICS ──────────────────────────────────────────────────────
    story += [h1("5. Fee Economics & Break-Even Analysis"), hr()]

    story += [
        h2("5.1  Drift Protocol Fee Structure"),
    ]
    fee_data = [
        ["Fee Type", "Rate", "Applied when"],
        ["Taker fee (open)", "0.06%", "Always (market orders on Drift)"],
        ["Taker fee (close)", "0.06%", "Always (market orders on Drift)"],
        ["Round-trip total", "0.12%", "Per completed trade"],
        ["Maker rebate (optional)", "−0.02%", "Only if order joins book (limit order)"],
    ]
    story.append(tbl(fee_data, [4*cm, 3*cm, 9.3*cm]))
    story.append(sp())

    story += [
        h2("5.2  Net P&L Formula"),
        p("The exact formula used by executor.py for paper and live mode:"),
        mono("gross_pct  = (exit_price − entry_price) / entry_price       [LONG]"),
        mono("gross_pct  = (entry_price − exit_price) / entry_price       [SHORT]"),
        mono("gross_usdc = position_size_usdc × gross_pct"),
        mono("fees_usdc  = position_size_usdc × 0.0012"),
        mono("net_pnl    = gross_usdc − fees_usdc"),
        mono("returned   = position_size_usdc + net_pnl"),
        mono("new_balance = old_balance + returned"),
        sp(),

        h2("5.3  Break-Even Win Rate"),
        p("For a strategy to break even (expected value = 0), the win rate "
          "must satisfy:"),
        mono("WR × E[win] = (1−WR) × E[loss]"),
        mono("WR = E[loss] / (E[win] + E[loss])"),
        p("Example with observed session averages:"),
    ]
    be_data = [
        ["Metric", "Observed (session 1)", "Required to break even"],
        ["Avg TRAIL win", "+0.067% net", "—"],
        ["Avg SL loss", "−0.333% net", "—"],
        ["Avg TIME loss", "−0.149% net", "—"],
        ["Avg all losses", "−0.241% net", "—"],
        ["Win rate achieved", "32% (6/19)", "78% minimum to break even"],
        ["Required signal probability", "≥ 78%", "Current threshold: 0.40–0.65"],
    ]
    story.append(tbl(be_data, [4.5*cm, 5*cm, 6.8*cm]))
    story.append(sp())

    story += [
        p("<b>Key insight:</b> The current bot is designed for high-frequency "
          "scalping on 1-minute bars. With a 0.12% round-trip fee, a trade must "
          "move at least 0.12% in the right direction just to recover costs. "
          "On liquid 1-minute BTC bars, the typical range is 0.05–0.20%, "
          "making fee recovery the dominant challenge."),
        PageBreak(),
    ]

    # ── 6. DATA PIPELINE ──────────────────────────────────────────────────────
    story += [h1("6. Data Pipeline"), hr()]

    story += [
        h2("6.1  Discovery Scoring"),
        p("CoinGecko returns coins sorted by 24h USD volume. The bot reorders "
          "them by a <i>mover score</i> that rewards both velocity and liquidity:"),
        mono("score = |price_change_24h_%| × log₁₀(volume_24h_USD)"),
        p("Example: SOL up 8% on $4B volume scores 8 × 9.60 = <b>76.8</b>. "
          "BTC up 2% on $30B volume scores 2 × 10.48 = <b>20.9</b>. "
          "SOL ranks higher because it moves faster relative to its size."),
        sp(),

        h2("6.2  Historical Data Download"),
        p("Kraken is preferred for mainstream coins (BTC, ETH, SOL, XRP, DOGE) "
          "because it provides accurate USD prices directly. GeckoTerminal is "
          "used for Solana-native tokens (WIF, BONK, JTO, etc.) that are not "
          "on Kraken. The history module:"),
    ]
    story += bullet([
        "Requests 1-minute OHLCV for the last 30 days (43,200 bars maximum)",
        "Saves to <font face='Courier'>data/{SYMBOL}_1m.csv</font> with columns: open, high, low, close, volume",
        "Returns path; ml_scorer.load_candles() parses it",
    ])
    story += [
        sp(),
        h2("6.3  Live Feed Architecture"),
        p("DriftFeed runs two parallel daemon threads:"),
        sp(0.2),
    ]
    feed_data = [
        ["Thread", "Name", "Interval", "Purpose"],
        ["Bar loop", "drift-bars", "30 s", "Polls Kraken OHLC, detects new closed bars, appends to 300-bar deque, sets ready flag → triggers ML predict on main loop"],
        ["Tick loop", "drift-ticks", "1 s", "Polls Kraken Ticker last-trade price for live SL/TP/trail monitoring between bar closes"],
    ]
    story.append(tbl(feed_data, [2.2*cm, 2.8*cm, 1.8*cm, 9.5*cm]))
    story.append(sp())
    story += [
        p("The bar loop staggers requests (0.5 s between symbols) to avoid "
          "hitting Kraken's 15 req/s public rate limit. With 5 symbols, total "
          "requests ≈ 5×2 + 5×1 = 15/min tick + 10/30min bar ≪ limit."),
        PageBreak(),
    ]

    # ── 7. DASHBOARD ──────────────────────────────────────────────────────────
    story += [h1("7. Dashboard & REST API"), hr()]

    story += [
        h2("7.1  Endpoints"),
        sp(0.2),
    ]
    api_data = [
        ["Endpoint", "Method", "Returns"],
        ["/", "GET", "HTML dashboard — equity chart, open positions, trade log, bot controls"],
        ["/api/state", "GET", "JSON: balance, start_balance, positions{}, prices{}, watchlist[], logs[]"],
        ["/api/trades", "GET", "JSON array: all closed trades with ts, symbol, direction, entry, exit, pnl_usdc, pnl_pct, reason, duration"],
        ["/api/logs", "GET", "JSON array: last 200 log lines"],
        ["/api/control", "POST", "Body: {action: start|pause|stop|restart} — controls bot lifecycle"],
        ["/api/position/<sym>", "POST", "Body: {action: stay|close} — extend time-stop or manually close"],
    ]
    story.append(tbl(api_data, [4.5*cm, 1.8*cm, 10*cm]))
    story.append(sp())

    story += [
        h2("7.2  Equity Calculation"),
        p("The dashboard displays total equity (cash + unrealised P&L) "
          "updated every 100 ms:"),
        mono("open_equity = Σ (position.usdc_size + position.pnl_usdc)"),
        mono("total_equity = free_cash_balance + open_equity"),
        mono("pnl_pct_shown = (total_equity − start_balance) / start_balance × 100"),
        p("The <b>pnl_pct</b> field on individual trades is net-of-fees "
          "(pnl_usdc / usdc_size × 100), so a +0.06% trail exit means the "
          "bot grossed ~0.18% and paid 0.12% in fees."),
        PageBreak(),
    ]

    # ── 8. PER-SYMBOL TUNING ──────────────────────────────────────────────────
    story += [h1("8. Per-Symbol Tuning  (drift_markets.py)"), hr()]

    sym_data = [
        ["Symbol", "Market Index", "TP%", "SL%", "Horizon", "Kraken Pair", "Notes"],
        ["BTC",  "1",  "0.30", "0.25", "30", "XBTUSD",  "Largest cap; slow mover; wider SL"],
        ["ETH",  "2",  "0.30", "0.20", "30", "ETHUSD",  "High liquidity; moderate volatility"],
        ["SOL",  "0",  "0.30", "0.15", "25", "SOLUSD",  "Fastest of the three; tighter SL"],
        ["XRP",  "37", "0.30", "0.15", "25", "XRPUSD",  "News-driven; strong SHORT model (AUC 0.90)"],
        ["DOGE", "9",  "0.20", "0.10", "30", "XDGUSD",  "Tight TP/SL; high-frequency signals"],
        ["AVAX", "5",  "0.80", "0.40", "25", "AVAXUSD", "Higher volatility; wider band needed"],
        ["LINK", "10", "0.50", "0.25", "25", "LINKUSD", "Mid-cap; balanced TP/SL"],
        ["WIF",  "—",  "1.00", "0.50", "20", "GeckoTerm","Solana memecoin; wide swings"],
        ["BONK", "—",  "1.50", "0.75", "15", "GeckoTerm","Micro-cap; very wide TP/SL"],
    ]
    story.append(tbl(sym_data, [1.5*cm, 2.2*cm, 1.2*cm, 1.2*cm, 2*cm, 2.8*cm, 5.4*cm]))
    story.append(sp())

    story += [
        p("TP/SL percentages are used for <b>two independent purposes</b>:"),
    ]
    story += bullet([
        "<b>Label generation</b>: ml_scorer.build_labels() uses tp_pct/sl_pct to determine "
        "whether a historical bar is a 'win' or 'loss' during training.",
        "<b>Live position management</b>: executor places hard SL price = entry × (1 ± SL%); "
        "TP price is tracked but the profit-trail usually exits before TP is reached.",
    ])
    story.append(sp())
    story.append(PageBreak())

    # ── 9. CONFIGURATION REFERENCE ────────────────────────────────────────────
    story += [h1("9. Configuration Reference  (.env)"), hr()]

    cfg_data = [
        ["Variable", "Default", "Description"],
        ["DRIFT_PAPER", "true", "Paper-simulate all trades locally (false = live Drift SDK)"],
        ["CAPITAL_USDC", "224.0", "Starting USDC balance for paper mode (live uses wallet balance)"],
        ["TRADE_PCT", "0.20", "Fraction of current balance allocated per trade (20%)"],
        ["MIN_TRADE_USDC", "5.0", "Minimum trade size in USDC"],
        ["MAX_CONCURRENT", "5", "Maximum number of positions open simultaneously"],
        ["MAX_HOLD_MINUTES", "15", "Time-stop: close position if not profitable after N minutes"],
        ["COOLDOWN_SECONDS", "90", "Seconds to wait after any exit before re-entering same symbol"],
        ["TP_PCT", "1.0", "Global take-profit % (overridden per-symbol in drift_markets.py)"],
        ["SL_PCT", "0.5", "Global stop-loss % (overridden per-symbol in drift_markets.py)"],
        ["ML_THRESHOLD", "0.55", "Global probability threshold (overridden per-symbol in main.py)"],
        ["TEST_SYMBOLS", "(empty)", "Comma-separated list to bypass discovery, e.g. BTC,ETH,SOL"],
        ["HISTORY_DAYS", "30", "Days of 1-minute candles to download for training"],
        ["DISCOVERY_INTERVAL_HOURS", "3.0", "Hours between watchlist refresh cycles"],
        ["MIN_VOLUME_USD", "10000000", "Minimum 24h USD volume to qualify for discovery ($10M)"],
        ["MIN_CHANGE_PCT", "3.0", "Minimum 24h price change % to qualify for discovery"],
        ["MAX_SYMBOLS", "5", "Maximum number of symbols to trade simultaneously"],
        ["DASHBOARD_PORT", "8080", "HTTP port for the dashboard / REST API"],
        ["HELIUS_RPC_URL", "(required live)", "Solana RPC endpoint (Helius recommended)"],
        ["WALLET_PRIVATE_KEY", "(required live)", "Solana wallet private key in base58 format"],
    ]
    story.append(tbl(cfg_data, [4.5*cm, 2.5*cm, 9.3*cm]))
    story.append(PageBreak())

    # ── 10. BACKTEST ──────────────────────────────────────────────────────────
    story += [h1("10. Backtesting"), hr()]

    story += [
        h2("10.1  How the Backtest Works"),
        p("backtest.py replays the last N hours of history bar-by-bar through "
          "the exact same code paths as the live bot:"),
    ]
    story += bullet([
        "Downloads/loads same CSV files used for training",
        "Trains fresh LONG + SHORT models on 70% of data",
        "Replays remaining 30% bar-by-bar via SimulatedFeed",
        "Runs the same _on_bar() → predict → open_position logic",
        "Runs the same _manage_positions() SL/TRAIL/TIME logic at each bar",
        "Reports per-symbol WR, P&L, close-reason breakdown",
    ])
    story += [
        sp(),
        h2("10.2  Running a Backtest"),
        mono("cd bybit_bot"),
        mono("python backtest.py                  # default: last 3 hours, all symbols"),
        mono("python backtest.py --hours 6         # 6-hour window"),
        mono("python backtest.py --symbols BTC ETH # specific symbols only"),
        sp(),
        h2("10.3  Interpreting Results"),
        p("Sample output from a recent run (3-hour window, 4 symbols):"),
        mono("BTC: LONG AUC=0.596  base_wr=7.6%  | SHORT AUC=0.602  base_wr=22.0%\n"
             "ETH: LONG AUC=0.754  base_wr=23.5% | SHORT AUC=0.547  base_wr=29.5%\n"
             "XRP: LONG AUC=0.724  base_wr=12.9% | SHORT AUC=0.902  base_wr=8.3%\n"
             "SOL: LONG AUC=0.733  base_wr=34.1% | SHORT AUC=0.789  base_wr=29.5%\n"
             "\n"
             "Trades: 14  |  Win rate: 21.4%  (3W / 11L)\n"
             "End: $996.69  |  P&L: −$3.31  (−0.33%)\n"
             "Close reasons:\n"
             "  SL   :  4 trades  avg −$0.33\n"
             "  TIME :  5 trades  avg −$0.39\n"
             "  TRAIL:  2 trades  avg +$0.08"),
        sp(0.3),
        p("<b>Key metrics to watch:</b>"),
    ]
    story += bullet([
        "<b>AUC &gt; 0.60</b>: Model is learning something real",
        "<b>base_wr &gt; 5%</b>: Enough wins in training data for the model to calibrate",
        "<b>WR &gt; 40%</b> with avg_win &gt; avg_loss: Strategy has positive expectation",
        "<b>Avg TRAIL win</b> should be at least 2× the round-trip fee (0.24%+)",
    ])
    story.append(sp())
    story.append(PageBreak())

    # ── 11. DEPLOYMENT ────────────────────────────────────────────────────────
    story += [h1("11. Deployment Guide"), hr()]

    story += [
        h2("11.1  Paper Mode (Safe Start)"),
    ]
    story += bullet([
        "Set DRIFT_PAPER=true in bybit_bot/.env (default)",
        "Set CAPITAL_USDC to your intended starting balance",
        "Run: <font face='Courier'>cd bybit_bot &amp;&amp; python main.py</font>",
        "Dashboard at http://localhost:8080",
        "Monitor for at least 100 trades before evaluating edge",
    ])
    story += [
        sp(),
        h2("11.2  Going Live on Drift Protocol"),
    ]
    story += bullet([
        "Set DRIFT_PAPER=false",
        "Set HELIUS_RPC_URL to your Helius endpoint",
        "Set WALLET_PRIVATE_KEY to your Solana wallet private key (base58)",
        "Install Drift dependencies: pip install driftpy anchorpy",
        "Fund wallet with USDC on Solana (Drift uses USDC as collateral)",
        "Set CAPITAL_USDC = 0 (live mode reads real wallet balance)",
        "<b>Run backtest first</b> and confirm WR ≥ 40% before going live",
    ])
    story += [
        sp(),
        h2("11.3  Restart and Model Refresh"),
        p("From the dashboard: click <b>Restart</b>. The bot will:"),
    ]
    story += bullet([
        "Spawn a new Python process",
        "Re-run discovery (may change watchlist)",
        "Retrain all models on fresh history",
        "Resume trading with updated weights",
    ])
    story += [
        p("To force full retraining (e.g. after adding features): delete "
          "<font face='Courier'>data/weights/*.json</font> before restarting."),
        sp(),
        PageBreak(),
    ]

    # ── 12. RISK SUMMARY ─────────────────────────────────────────────────────
    story += [h1("12. Risk Summary"), hr()]

    story += [
        p("The following table summarises all material risks in the current design:"),
        sp(0.2),
    ]
    risk_data = [
        ["Risk", "Severity", "Current mitigation", "Recommended improvement"],
        ["Fee drag (0.12% RT)", "High", "TRAIL exit ensures minimum +0.02% net", "Raise BREAKEVEN_PCT to 0.25%"],
        ["Low win rate (~30%)", "High", "Per-symbol AUC gates, quality thresholds", "Longer training window (90+ days)"],
        ["Model bias to one direction", "Medium", "Dual LONG/SHORT models trained independently", "Re-discover watchlist more often"],
        ["Correlated SL hits", "Medium", "MAX_CONCURRENT cap at 5", "Add portfolio-level drawdown stop"],
        ["Training data staleness", "Medium", "Re-trains every restart / re-discovery", "Schedule daily retraining"],
        ["Symbol churn (re-entering too fast)", "Low", "90s cooldown after ALL exit types", "Add consecutive-loss counter per symbol"],
        ["Live slippage vs paper", "Medium", "Paper mode for testing", "Validate with small real-money test first"],
        ["Drift Protocol smart contract risk", "Low", "Paper mode default; open-source protocol", "Monitor Drift audit reports"],
    ]
    story.append(tbl(risk_data, [3.5*cm, 1.8*cm, 5*cm, 6*cm]))
    story.append(sp(1.5))

    story += [
        hr(),
        p("Document generated by SkillOye Trade Bot v5 · All mathematics verified "
          "against live executor.py · Paper mode active · Last updated 2026-06-22",
          S("Normal", fontSize=8, textColor=MGRAY, alignment=TA_CENTER)),
    ]

    doc.build(story)
    print(f"PDF written -> {OUT}")


if __name__ == "__main__":
    build()
