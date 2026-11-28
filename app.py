# portfolio-rebalancer
A portfolio rebalancer built with Python. Enter what you own and your target allocation, or just an amount of cash, and get an exact list of what to buy, sell and hold, share by share.
"""Portfolio Rebalancer - one-file Streamlit app.

Run:  pip install streamlit pandas altair yfinance
      streamlit run app.py
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

# =====================================================================
# PART 1 - THE MATH (rebalancing engine)
# =====================================================================
from dataclasses import dataclass, field
from typing import Literal

Mode = Literal["full", "buy_only"]
EPS = 1e-9


@dataclass
class Holding:
    ticker: str
    shares: float
    price: float
    target_pct: float  # e.g. 60 for 60%


@dataclass
class Trade:
    ticker: str
    action: Literal["BUY", "SELL", "HOLD"]
    shares: float          # always >= 0
    price: float
    amount: float          # signed: + spent, - received
    shares_after: float
    value_now: float
    value_after: float
    weight_now: float      # percent
    weight_after: float    # percent
    weight_target: float   # percent (normalised to sum 100)


@dataclass
class Plan:
    trades: list[Trade]
    total_value: float
    cash_start: float
    cash_left: float
    warnings: list[str] = field(default_factory=list)

    @property
    def buys(self) -> list[Trade]:
        return [t for t in self.trades if t.action == "BUY"]

    @property
    def sells(self) -> list[Trade]:
        return [t for t in self.trades if t.action == "SELL"]


@dataclass
class _A:
    ticker: str
    shares: float
    price: float
    wt: float              # target weight as fraction (normalised)
    cur: float = 0.0
    tgt_val: float = 0.0
    trade: float = 0.0     # signed shares
    in_band: bool = False

    def gap(self) -> float:
        return self.tgt_val - (self.cur + self.trade * self.price)


def _pos(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if v > 0 else 0.0


def rebalance(
    holdings: list[Holding],
    cash: float = 0.0,
    mode: Mode = "full",
    fractional: bool = False,
    tolerance_pct: float = 0.0,
) -> Plan:
    """Compute the trades that move `holdings` (+ `cash`) toward their targets.

    tolerance_pct: in "full" mode, assets whose weight is within ±tolerance
    percentage points of target are left alone (HOLD).
    """
    warnings: list[str] = []
    cash = _pos(cash)
    cash_start = cash

    assets: list[_A] = []
    for h in holdings:
        ticker = (h.ticker or "").strip().upper()
        if not ticker:
            continue
        price = _pos(h.price)
        if price == 0:
            warnings.append(f"{ticker} has no price, so it was left out.")
            continue
        assets.append(_A(ticker, _pos(h.shares), price, _pos(h.target_pct)))

    w_sum = sum(a.wt for a in assets)
    if assets and abs(w_sum - 100) > 0.01:
        if w_sum > 0:
            warnings.append(f"Targets add up to {w_sum:g}%, so they were scaled to 100%.")
        else:
            warnings.append("No target percentages were set.")
    for a in assets:
        a.wt = a.wt / w_sum if w_sum > 0 else 0.0
        a.cur = a.shares * a.price

    total = sum(a.cur for a in assets) + cash
    for a in assets:
        a.tgt_val = total * a.wt

    if mode == "full":
        cash = _full_rebalance(assets, cash, total, fractional, tolerance_pct / 100)
    elif mode == "buy_only":
        if cash == 0:
            warnings.append("Invest-cash mode never sells, so enter some cash to invest.")
        cash = _buy_only(assets, cash, total, fractional)
    else:
        raise ValueError(f"unknown mode {mode!r}")

    if not fractional:
        cash = _spend_leftover(assets, cash, mode)

    trades = []
    for a in assets:
        after = a.cur + a.trade * a.price
        action = "BUY" if a.trade > EPS else "SELL" if a.trade < -EPS else "HOLD"
        trades.append(Trade(
            ticker=a.ticker,
            action=action,
            shares=abs(a.trade) if action != "HOLD" else 0.0,
            price=a.price,
            amount=a.trade * a.price if action != "HOLD" else 0.0,
            shares_after=a.shares + a.trade,
            value_now=a.cur,
            value_after=after,
            weight_now=100 * a.cur / total if total else 0.0,
            weight_after=100 * after / total if total else 0.0,
            weight_target=100 * a.wt,
        ))
    order = {"SELL": 0, "BUY": 1, "HOLD": 2}
    trades.sort(key=lambda t: (order[t.action], -abs(t.amount)))
    return Plan(trades, total, cash_start, max(0.0, cash), warnings)


def _full_rebalance(assets: list[_A], cash: float, total: float, frac: bool, tol: float) -> float:
    for a in assets:
        cur_w = a.cur / total if total else 0.0
        if abs(cur_w - a.wt) < tol:
            a.in_band = True
            continue
        diff_sh = (a.tgt_val - a.cur) / a.price
        if frac:
            a.trade = diff_sh
        elif diff_sh < 0:
            a.trade = -min(a.shares, round(-diff_sh))
        else:
            a.trade = float(int(diff_sh + EPS))

    cash -= sum(a.trade * a.price for a in assets)
    if cash < -EPS:  # held assets or rounding left us short: trim buys
        if frac:
            buy_cost = sum(a.trade * a.price for a in assets if a.trade > 0)
            scale = max(0.0, (buy_cost + cash) / buy_cost) if buy_cost else 0.0
            for a in assets:
                if a.trade > 0:
                    a.trade *= scale
            cash = 0.0
        else:
            while cash < -EPS:
                buyers = [a for a in assets if a.trade > 0]
                if not buyers:
                    break
                least_needed = min(buyers, key=lambda a: a.gap())
                least_needed.trade -= 1
                cash += least_needed.price
    return cash


def _buy_only(assets: list[_A], cash: float, total: float, frac: bool) -> float:
    """Water-filling: find level L where sum(max(0, L*w - cur)) == cash."""
    if cash <= 0 or not any(a.wt for a in assets):
        return cash

    def need(level: float) -> float:
        return sum(max(0.0, level * a.wt - a.cur) for a in assets)

    lo, hi = 0.0, total * 2 + 1
    for _ in range(200):
        mid = (lo + hi) / 2
        if need(mid) > cash:
            hi = mid
        else:
            lo = mid
    for a in assets:
        buy_value = max(0.0, lo * a.wt - a.cur)
        a.trade = buy_value / a.price if frac else float(int(buy_value / a.price + EPS))
    left = cash - sum(a.trade * a.price for a in assets)
    return 0.0 if frac and abs(left) < 0.01 else left


def _spend_leftover(assets: list[_A], cash: float, mode: Mode) -> float:
    """Whole shares: buy one share at a time where it moves the mix closer to target."""
    for _ in range(1_000_000):
        candidates = [
            a for a in assets
            if a.price <= cash + EPS and a.wt > 0 and a.gap() > a.price / 2
            and not (mode == "full" and a.in_band)
        ]
        if not candidates:
            break
        best = max(candidates, key=lambda a: a.gap() / a.tgt_val)
        best.trade += 1
        cash -= best.price
    return cash


# =====================================================================
# PART 2 - LIVE PRICES (optional, from Yahoo Finance)
# =====================================================================
def fetch_prices(tickers: list[str]) -> tuple[dict[str, float], list[str]]:
    """Return ({ticker: last price}, [tickers that failed])."""
    try:
        import yfinance as yf
    except ImportError:
        return {}, list(tickers)

    prices: dict[str, float] = {}
    failed: list[str] = []
    for t in tickers:
        try:
            hist = yf.Ticker(t).history(period="5d", auto_adjust=False)
            close = hist["Close"].dropna()
            if close.empty:
                failed.append(t)
            else:
                prices[t] = round(float(close.iloc[-1]), 4)
        except Exception:
            failed.append(t)
    return prices, failed


# =====================================================================
# PART 3 - THE WEBSITE (Streamlit user interface)
# =====================================================================
st.set_page_config(page_title="Portfolio Rebalancer", layout="wide")

# ---------------- Look & feel: soft neutrals, serif headings, no icons ----------------
IVORY, OAT, LINEN, MOCHA, ESPRESSO, TAUPE = "#FAF7F2", "#F2ECE4", "#E6DDD2", "#9C8370", "#3B3430", "#8E847B"
SAGE, SAGE_BG, ROSE, ROSE_BG, SAND_BG = "#6F7D64", "#E8ECE2", "#A2675C", "#F3E4DF", "#EFE9E1"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;500;600&family=Jost:wght@300;400;500&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, p, label, input, button, textarea, select {{
    font-family: 'Jost', 'Helvetica Neue', sans-serif !important;
    font-weight: 300;
    color: {ESPRESSO};
}}
.stApp {{ background: {IVORY}; }}
section[data-testid="stSidebar"] {{ background: {OAT}; border-right: 1px solid {LINEN}; }}
h1, h2, h3, h4 {{
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    font-weight: 500 !important;
    color: {ESPRESSO} !important;
    letter-spacing: 0.01em;
}}
h1 {{ font-size: 3.2rem !important; font-weight: 400 !important; padding-bottom: 0 !important; }}
h2 {{ font-size: 1.9rem !important; }}
h3 {{ font-size: 1.5rem !important; }}

/* hide Streamlit's toolbar, menu and deploy button */
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {{ display: none !important; }}

.eyebrow {{
    font-size: 0.72rem; letter-spacing: 0.28em; text-transform: uppercase;
    color: {TAUPE}; margin-bottom: -0.4rem;
}}
.lede {{ color: {TAUPE}; font-size: 1.02rem; max-width: 46rem; line-height: 1.7; }}
.note {{ color: {TAUPE}; font-size: 0.85rem; font-style: italic; }}
.soft-warn {{
    background: {SAND_BG}; border-left: 2px solid {MOCHA}; padding: 0.6rem 0.9rem;
    font-size: 0.88rem; color: {ESPRESSO}; border-radius: 2px; margin: 0.3rem 0;
}}
hr {{ border-color: {LINEN} !important; }}

/* metrics */
[data-testid="stMetric"] {{
    background: #FFFFFF; border: 1px solid {LINEN}; border-radius: 14px; padding: 0.8rem 0.9rem;
}}
[data-testid="stMetricLabel"] p {{
    font-size: 0.7rem !important; letter-spacing: 0.18em; text-transform: uppercase; color: {TAUPE} !important;
}}
[data-testid="stMetricValue"] {{
    font-family: 'Cormorant Garamond', Georgia, serif !important; font-size: 1.75rem !important; color: {ESPRESSO};
}}

/* buttons */
.stButton button, .stDownloadButton button, [data-testid="stPopover"] button {{
    background: transparent; color: {ESPRESSO}; border: 1px solid {MOCHA}; border-radius: 999px;
    font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 400;
    padding: 0.5rem 0.9rem; white-space: nowrap;
}}
.stButton button:hover, .stDownloadButton button:hover, [data-testid="stPopover"] button:hover {{
    background: {MOCHA}; color: {IVORY}; border-color: {MOCHA};
}}

/* inputs */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {{
    background: #FFFFFF !important; border-color: {LINEN} !important; border-radius: 10px !important;
}}
/* no icons anywhere */
[data-testid="stFileUploader"] svg, [data-testid="stFileUploader"] [data-testid="stIconMaterial"],
[data-testid="stPopover"] svg, [data-testid="stPopover"] [data-testid="stIconMaterial"] {{ display: none !important; }}
[data-testid="stFileUploaderDropzone"] button {{
    border: 1px solid {MOCHA}; border-radius: 999px; background: transparent; color: {ESPRESSO};
    font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase;
}}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {{
    border: 1px solid {LINEN}; border-radius: 14px; overflow: hidden; background: #FFFFFF;
}}
</style>
""", unsafe_allow_html=True)

COLUMNS = ["Ticker", "Shares", "Price", "Target %"]
EXAMPLES = {
    "Existing portfolio": (pd.DataFrame([
        ["VTI", 120, 285.40, 50],
        ["VXUS", 150, 63.10, 20],
        ["BND", 60, 72.80, 20],
        ["GLD", 25, 245.00, 10],
    ], columns=COLUMNS), 1500.0),
    "Start from cash": (pd.DataFrame([
        ["VOO", 0, 540.20, 60],
        ["VXUS", 0, 63.10, 25],
        ["BND", 0, 72.80, 15],
    ], columns=COLUMNS), 10000.0),
}

if "holdings" not in st.session_state:
    st.session_state.holdings = EXAMPLES["Existing portfolio"][0].copy()
    st.session_state.cash = EXAMPLES["Existing portfolio"][1]
    st.session_state.is_example = True
    st.session_state.editor_key = 0


def load_df(df: pd.DataFrame, cash: float | None = None, example: bool = False) -> None:
    st.session_state.holdings = df[COLUMNS].copy()
    if cash is not None:
        st.session_state.cash = cash
    st.session_state.is_example = example
    st.session_state.editor_key += 1  # force the editor to redraw with new data


# ---------------- Sidebar: settings ----------------
with st.sidebar:
    st.header("Settings")
    mode_label = st.radio(
        "Mode",
        ["Rebalance (buy & sell)", "Invest cash only (no selling)"],
    )
    mode = "full" if mode_label.startswith("Rebalance") else "buy_only"
    cash = st.number_input("Cash to invest ($)", min_value=0.0, step=100.0, key="cash")
    fractional = st.toggle("Fractional shares allowed", value=False)
    tolerance = 0.0
    if mode == "full":
        tolerance = st.slider("Hold if within ±% of target", 0.0, 10.0, 1.0, 0.5)

    st.divider()
    st.subheader("Load / save")
    ex = st.selectbox("Example", list(EXAMPLES))
    if st.button("Load example", width="stretch"):
        df, c = EXAMPLES[ex]
        load_df(df, c, example=True)
        st.rerun()
    up = st.file_uploader("Import holdings (CSV)", type="csv")
    if up is not None and st.session_state.get("last_upload") != up.file_id:
        try:
            df = pd.read_csv(up)
            df.columns = [c.strip() for c in df.columns]
            rename = {c: n for c in df.columns for n in COLUMNS if c.lower() == n.lower()}
            df = df.rename(columns=rename)
            for c in COLUMNS:
                if c not in df.columns:
                    df[c] = 0 if c != "Ticker" else ""
            st.session_state.last_upload = up.file_id
            load_df(df)
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Couldn't read that CSV: {e}")
    st.download_button("Download holdings",
                       st.session_state.holdings.to_csv(index=False).encode(),
                       "holdings.csv", "text/csv", width="stretch")

# ---------------- Main ----------------
st.markdown('<p class="eyebrow">Your allocation, refined</p>', unsafe_allow_html=True)
st.title("Portfolio Rebalancer")
st.markdown('<p class="lede">Tell it what you own and the mix you want. It returns a calm, exact list of '
            'what to buy, sell and hold. Starting fresh? Leave shares at zero and add your cash in the sidebar.</p>',
            unsafe_allow_html=True)
st.write("")

left, right = st.columns([1, 1.2], gap="large")

with left:
    st.subheader("Your portfolio")
    if st.session_state.is_example:
        st.markdown('<p class="note">Example holdings shown. Replace them with your own.</p>',
                    unsafe_allow_html=True)

    edited = st.data_editor(
        st.session_state.holdings,
        key=f"editor_{st.session_state.editor_key}",
        num_rows="dynamic",
        width="stretch",
        column_config={
            "Ticker": st.column_config.TextColumn(required=True),
            "Shares": st.column_config.NumberColumn(min_value=0.0, format="%.4g"),
            "Price": st.column_config.NumberColumn("Price ($)", min_value=0.0, format="$%.2f"),
            "Target %": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, format="%.2f%%"),
        },
    )
    if not edited.equals(st.session_state.holdings):
        st.session_state.holdings = edited.reset_index(drop=True)
        st.session_state.is_example = False

    tsum = pd.to_numeric(edited["Target %"], errors="coerce").fillna(0).sum()
    c1, c2 = st.columns([3, 2])
    if abs(tsum - 100) < 0.01:
        c1.markdown('<p class="note">Targets add up to 100%.</p>', unsafe_allow_html=True)
    else:
        c1.markdown(f'<p class="soft-warn">Targets add up to {tsum:g}%. They will be scaled to 100%.</p>',
                    unsafe_allow_html=True)
    if c2.button("Refresh prices", width="stretch"):
        tickers = [str(t).strip().upper() for t in edited["Ticker"] if str(t).strip() and str(t) != "nan"]
        with st.spinner("Fetching prices…"):
            prices, failed = fetch_prices(tickers)
        df = edited.copy()
        df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
        df["Price"] = [prices.get(t, p) for t, p in zip(df["Ticker"], df["Price"])]
        load_df(df)
        if prices:
            st.toast(f"Updated {len(prices)} price(s)")
        if failed:
            st.session_state.price_fail = failed
        st.rerun()
    if st.session_state.pop("price_fail", None):
        st.markdown('<p class="soft-warn">Some prices could not be fetched. Check the tickers '
                    'or enter the prices by hand.</p>', unsafe_allow_html=True)

holdings = [
    Holding(str(r["Ticker"]) if pd.notna(r["Ticker"]) else "", r["Shares"], r["Price"], r["Target %"])
    for _, r in edited.iterrows()
]
plan = rebalance(holdings, cash=cash, mode=mode, fractional=fractional, tolerance_pct=tolerance)

with right:
    st.subheader("Trade ticket")
    m = st.columns([2.1, 1, 1, 1.4])
    m[0].metric("Total value", f"${plan.total_value:,.0f}")
    m[1].metric("Buys", len(plan.buys))
    m[2].metric("Sells", len(plan.sells))
    m[3].metric("Cash left", f"${plan.cash_left:,.0f}")
    for w in plan.warnings:
        st.markdown(f'<p class="soft-warn">{w}</p>', unsafe_allow_html=True)

    if plan.trades:
        fmt_sh = (lambda x: f"{x:,.4f}".rstrip("0").rstrip(".")) if fractional else (lambda x: f"{x:,.0f}")
        rows = [{
            "Action": t.action,
            "Ticker": t.ticker,
            "Shares": "—" if t.action == "HOLD" else fmt_sh(t.shares),
            "Amount": "—" if t.action == "HOLD" else f"{'+' if t.amount > 0 else '−'}${abs(t.amount):,.2f}",
            "Own after": fmt_sh(t.shares_after),
            "After %": f"{t.weight_after:.1f}%",
            "Target %": f"{t.weight_target:.1f}%",
        } for t in plan.trades]
        tdf = pd.DataFrame(rows)

        def color_action(v: str) -> str:
            return {"BUY": f"background-color:{SAGE_BG};color:{SAGE};font-weight:500;letter-spacing:0.12em",
                    "SELL": f"background-color:{ROSE_BG};color:{ROSE};font-weight:500;letter-spacing:0.12em",
                    "HOLD": f"background-color:{SAND_BG};color:{TAUPE};font-weight:500;letter-spacing:0.12em"}.get(v, "")

        st.dataframe(tdf.style.map(color_action, subset=["Action"]),
                     hide_index=True, width="stretch")

        text = "\n".join(
            f"HOLD  {t.ticker}" if t.action == "HOLD"
            else f"{t.action:<5} {fmt_sh(t.shares)} {t.ticker} @ ${t.price:,.2f}  (${abs(t.amount):,.2f})"
            for t in plan.trades
        ) + f"\nCash left over: ${plan.cash_left:,.2f}"
        d1, d2 = st.columns(2)
        d1.download_button("Download trades", tdf.to_csv(index=False).encode(), "trades.csv",
                           "text/csv", width="stretch")
        with d2.popover("Show as text", width="stretch"):
            st.code(text, language=None)

        st.write("")
        st.subheader("Allocation")
        st.markdown('<p class="note">Now, after these trades, and your target.</p>', unsafe_allow_html=True)
        chart_df = pd.DataFrame(
            [{"Ticker": t.ticker, "Stage": s, "Weight %": w}
             for t in plan.trades
             for s, w in (("Now", t.weight_now), ("After", t.weight_after), ("Target", t.weight_target))]
        )
        chart = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4, height=9).encode(
            y=alt.Y("Ticker:N", title=None),
            x=alt.X("Weight %:Q", title="Weight %"),
            yOffset=alt.YOffset("Stage:N", sort=["Now", "After", "Target"]),
            color=alt.Color("Stage:N", sort=["Now", "After", "Target"],
                            scale=alt.Scale(range=[LINEN, MOCHA, "#D4B8A8"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Ticker", "Stage", alt.Tooltip("Weight %:Q", format=".1f")],
        ).properties(height=max(160, 60 * len(plan.trades))).configure(
            font="Jost", background="transparent",
        ).configure_axis(
            grid=False, domainColor=LINEN, tickColor=LINEN, labelColor=TAUPE, titleColor=TAUPE,
            labelFont="Jost", titleFont="Jost", titleFontWeight=300,
        ).configure_view(strokeWidth=0).configure_legend(labelColor=TAUPE, labelFont="Jost")
        st.altair_chart(chart, width="stretch")
    else:
        st.markdown('<p class="note">Add at least one holding with a price to see your trades.</p>',
                    unsafe_allow_html=True)

st.divider()
st.markdown('<p class="note">This is a calculator. It follows the target mix you set and does not pick investments. '
            'It ignores taxes, fees and bid/ask spreads, and selling in a taxable account can create '
            'capital gains. Check prices before you trade.</p>', unsafe_allow_html=True)
            