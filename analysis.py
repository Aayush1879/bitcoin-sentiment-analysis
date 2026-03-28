import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors

# import seaborn as sns
import warnings

warnings.filterwarnings("ignore")


# DATA LOADING, CLEANING & EDA
# Load raw datasets ─────────────────────────────────────────────────────
trades_raw = pd.read_csv("data/historical_data.csv")
fg_raw = pd.read_csv("data/fear_greed_index.csv")

print(f"Loaded trades:   {trades_raw.shape[0]:,} rows × {trades_raw.shape[1]} columns")
print(f"Loaded fear/greed: {fg_raw.shape[0]:,} rows × {fg_raw.shape[1]} columns")

# Inspect raw structure ─────────────────────────────────────────────────
print("\n── Trades columns:")
for col in trades_raw.columns:
    print(
        f"{col:25s}  dtype={trades_raw[col].dtype}  "
        f"nulls={trades_raw[col].isnull().sum()}"
    )

print("\n── Fear/Greed columns:")
for col in fg_raw.columns:
    print(f"   {col:25s}  dtype={fg_raw[col].dtype}")

# Parse and normalise dates ─────────────────────────────────────────────
# Trades use dd-mm-yyyy HH:MM format; parse with dayfirst=True
trades_raw["date"] = pd.to_datetime(
    trades_raw["Timestamp IST"], dayfirst=True
).dt.date.astype(str)

# Fear/Greed already has a clean date column
fg_raw["date"] = pd.to_datetime(fg_raw["date"]).dt.date.astype(str)

print(
    f"\n── Trades date range:     {trades_raw['date'].min()}  →  {trades_raw['date'].max()}"
)
print(f"── Fear/Greed date range: {fg_raw['date'].min()}  →  {fg_raw['date'].max()}")

#  Merge datasets on date ────────────────────────────────────────────────
# Left join keeps all trades; fills NaN for any unmatched dates
df = trades_raw.merge(
    fg_raw[["date", "value", "classification"]], on="date", how="left"
)

unmatched = df["classification"].isnull().sum()
print(f"\n── Merge result: {df.shape[0]:,} rows | {unmatched} unmatched (dropping)")
df.dropna(subset=["classification"], inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"── Clean dataset: {df.shape[0]:,} rows")

# Enforce ordered categorical sentiment ─────────────────────────────────
SENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
df["classification"] = pd.Categorical(
    df["classification"], categories=SENT_ORDER, ordered=True
)

# Rename columns for convenience ───────────────────────────────────────
df.rename(
    columns={
        "Account": "account",
        "Coin": "coin",
        "Execution Price": "exec_price",
        "Size Tokens": "size_tokens",
        "Size USD": "size_usd",
        "Side": "side",
        "Direction": "direction",
        "Closed PnL": "closed_pnl",
        "Fee": "fee",
        "classification": "sentiment",
        "value": "fg_score",
    },
    inplace=True,
)

#  Derive helper columns ─────────────────────────────────────────────────
closed = df[df["closed_pnl"] != 0].copy()  # trades that actually closed a position
closed["win"] = (closed["closed_pnl"] > 0).astype(int)
closed["net_pnl"] = closed["closed_pnl"] - closed["fee"]  # after-fee PnL

# EDA statistics
print("\n── PnL Distribution (closed trades only):")
print(closed["closed_pnl"].describe().round(2))

print(f"\n── Unique accounts:  {df['account'].nunique()}")
print(f"── Unique coins:     {df['coin'].nunique()}")
print(f"── Direction values: {sorted(df['direction'].unique())}")
print(f"── Sentiment dist:\n{df['sentiment'].value_counts()}")

# Outlier check ────────────────────────────────────────────────────────
q99 = closed["closed_pnl"].quantile(0.99)
q01 = closed["closed_pnl"].quantile(0.01)
outliers = closed[(closed["closed_pnl"] > q99) | (closed["closed_pnl"] < q01)]
print(
    f"\n── Outliers (outside 1%–99%): {len(outliers):,} trades  "
    f"({len(outliers) / len(closed) * 100:.1f}% of closed trades)"
)
print(
    f"   Max PnL: ${closed['closed_pnl'].max():,.0f}  |  "
    f"Min PnL: ${closed['closed_pnl'].min():,.0f}"
)


#  CORE SENTIMENT PERFORMANCE ANALYSIS
print("\n\n📊 PHASE 2: CORE SENTIMENT PERFORMANCE ANALYSIS")
print("-" * 40)

# PnL statistics by sentiment ──────────────────────────────────────────
pnl_by_sent = (
    closed.groupby("sentiment")["closed_pnl"]
    .agg(["mean", "median", "sum", "count", "std"])
    .reindex(SENT_ORDER)
    .round(2)
)
pnl_by_sent.columns = ["avg_pnl", "median_pnl", "total_pnl", "n_trades", "std_pnl"]
print("\n── PnL by Sentiment:\n", pnl_by_sent)

#  Win rate by sentiment ─────────────────────────────────────────────────
wr_by_sent = (
    closed.groupby("sentiment")["win"].mean().reindex(SENT_ORDER) * 100
).round(2)
print("\n── Win Rate (%) by Sentiment:\n", wr_by_sent)

#  Trade volume by sentiment ─────────────────────────────────────────────
vol_by_sent = (
    df.groupby("sentiment")["size_usd"].sum().reindex(SENT_ORDER) / 1e6
).round(2)
print("\n── Volume ($M) by Sentiment:\n", vol_by_sent)

# Avg win vs avg loss per sentiment ────────────────────────────────────
win_avg = (
    closed[closed["win"] == 1]
    .groupby("sentiment")["closed_pnl"]
    .mean()
    .reindex(SENT_ORDER)
    .round(2)
)
loss_avg = (
    closed[closed["win"] == 0]
    .groupby("sentiment")["closed_pnl"]
    .mean()
    .reindex(SENT_ORDER)
    .round(2)
)
print("\n── Avg Win:\n", win_avg)
print("\n── Avg Loss:\n", loss_avg)

# Long vs Short new positions by sentiment ──────────────────────────────
direction_trades = df[df["direction"].isin(["Open Long", "Open Short"])].copy()
ls_ratio = (
    direction_trades.groupby(["sentiment", "direction"])
    .size()
    .unstack(fill_value=0)
    .reindex(SENT_ORDER)
)
print("\n── Long/Short Count by Sentiment:\n", ls_ratio)


# HIDDEN PATTERN DISCOVERY
print("\n\n🔍 PHASE 3: HIDDEN PATTERN DISCOVERY")
print("-" * 40)

#  Trade size (proxy for leverage appetite) by sentiment ─────────────────
# Larger trade size relative to the account's history = higher risk-taking
size_by_sent = (
    df.groupby("sentiment")["size_usd"]
    .agg(["mean", "median"])
    .reindex(SENT_ORDER)
    .round(2)
)
print("\n── Avg Trade Size ($) by Sentiment (leverage proxy):\n", size_by_sent)

#  Contrarian analysis — who profits in Extreme Fear? ────────────────────
ef_closed = closed[closed["sentiment"] == "Extreme Fear"]
ef_by_trader = (
    ef_closed.groupby("account")
    .agg(pnl=("closed_pnl", "sum"), wr=("win", "mean"), n=("closed_pnl", "count"))
    .sort_values("pnl", ascending=False)
)
ef_by_trader["label"] = ["…" + a[-6:].upper() for a in ef_by_trader.index]
print("\n── Trader PnL in Extreme Fear (top 5 contrarians):")
print(ef_by_trader.head(5)[["label", "pnl", "wr", "n"]].to_string())

# Top trader profiles ────────────────────────────────────────────────────
trader_profiles = (
    closed.groupby("account")
    .agg(
        total_pnl=("closed_pnl", "sum"),
        net_pnl=("net_pnl", "sum"),
        win_rate=("win", "mean"),
        n_trades=("closed_pnl", "count"),
        avg_trade_size=("size_usd", "mean"),
        avg_pnl_per_trade=("closed_pnl", "mean"),
        best_trade=("closed_pnl", "max"),
        worst_trade=("closed_pnl", "min"),
    )
    .sort_values("total_pnl", ascending=False)
)
trader_profiles["label"] = ["…" + a[-6:].upper() for a in trader_profiles.index]
print("\n── Top 10 Trader Profiles:")
print(
    trader_profiles.head(10)[
        ["label", "total_pnl", "win_rate", "n_trades", "avg_pnl_per_trade"]
    ]
    .round(2)
    .to_string()
)

#  Greed vs Fear: do traders take bigger positions during Greed? ──────────
greed_size = df[df["sentiment"].isin(["Greed", "Extreme Greed"])]["size_usd"].mean()
fear_size = df[df["sentiment"].isin(["Fear", "Extreme Fear"])]["size_usd"].mean()
size_diff = (greed_size - fear_size) / fear_size * 100
print(f"\n── Avg trade size during Greed:        ${greed_size:,.0f}")
print(f"── Avg trade size during Fear:         ${fear_size:,.0f}")
print(f"── Size increase during Greed vs Fear: {size_diff:+.1f}%")

#  Daily rolling win-rate trend ─────────────────────────────────────────
daily_stats = (
    closed.groupby("date")
    .agg(wr=("win", "mean"), fg=("fg_score", "mean"))
    .reset_index()
    .sort_values("date")
)
daily_stats["rolling_wr"] = daily_stats["wr"].rolling(30, min_periods=5).mean()

# Correlation between daily FG score and daily win rate
corr = daily_stats["fg"].corr(daily_stats["wr"])
print(f"\n── Pearson correlation (FG score vs daily win rate): r = {corr:.3f}")

# ── 3.6 Monthly PnL vs average FG score ──────────────────────────────────────
closed["month"] = pd.to_datetime(closed["date"]).dt.to_period("M")
monthly = (
    closed.groupby("month")
    .agg(pnl=("closed_pnl", "sum"), fg=("fg_score", "mean"))
    .reset_index()
)
monthly_corr = monthly["fg"].corr(monthly["pnl"])
print(f"── Pearson correlation (monthly avg FG vs monthly PnL): r = {monthly_corr:.3f}")

#  Best and worst sentiment for each trader ─────────────────────────────
best_sent = (
    closed.groupby(["account", "sentiment"])["closed_pnl"]
    .mean()
    .reset_index()
    .sort_values("closed_pnl", ascending=False)
    .groupby("account")
    .first()
    .rename(columns={"sentiment": "best_sentiment", "closed_pnl": "best_sent_avg_pnl"})
)
print("\n── Best Performing Sentiment per Trader (avg PnL):")
for acc, row in best_sent.iterrows():
    print(
        f"   …{acc[-6:].upper()}  →  {row['best_sentiment']}  "
        f"(${row['best_sent_avg_pnl']:.0f} avg per trade)"
    )

#  Liquidation analysis ──────────────────────────────────────────────────
liq = df[df["direction"].str.contains("Liquidated", na=False)]
liq_by_sent = liq.groupby("sentiment").size().reindex(SENT_ORDER).fillna(0).astype(int)
print("\n── Liquidation count by sentiment:")
print(liq_by_sent)


# VISUALISATION & EXPORT
print("\n\n🎨 PHASE 4: GENERATING CHARTS")
print("-" * 40)

# ── Shared styling ────────────────────────────────────────────────────────────
SENT_COLORS = {
    "Extreme Fear": "#c0392b",
    "Fear": "#e67e22",
    "Neutral": "#7f8c8d",
    "Greed": "#27ae60",
    "Extreme Greed": "#1e8449",
}
PALETTE = [SENT_COLORS[s] for s in SENT_ORDER]

BG = "#0d1117"
CARD = "#161b22"
GRID = "#21262d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
ACCENT = "#58a6ff"

plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": CARD,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "font.family": "DejaVu Sans",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
    }
)


def card_ax(ax, grid_axis="y"):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, zorder=0)


#  CHART 1: Main Dashboard (3×3) ─────────────────────────────────────────────
fig = plt.figure(figsize=(20, 16), facecolor=BG)
fig.suptitle(
    "Bitcoin Trader Performance vs Market Sentiment\n"
    "Hyperliquid On-Chain Analysis  |  May 2023 – May 2025",
    color=TEXT,
    fontsize=17,
    fontweight="bold",
    y=0.98,
)
gs = gridspec.GridSpec(
    3,
    3,
    figure=fig,
    hspace=0.52,
    wspace=0.38,
    top=0.93,
    bottom=0.06,
    left=0.07,
    right=0.97,
)

# Panel 1 — Avg PnL by sentiment
ax = fig.add_subplot(gs[0, 0])
bars = ax.bar(range(5), pnl_by_sent["avg_pnl"], color=PALETTE, width=0.6, zorder=3)
ax.set_xticks(range(5))
ax.set_xticklabels(["Ext.Fear", "Fear", "Neutral", "Greed", "Ext.Greed"], fontsize=7.5)
ax.set_title(
    "Avg Closed PnL per Trade\nby Sentiment",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
ax.set_ylabel("USD", color=MUTED, fontsize=8)
for b, v in zip(bars, pnl_by_sent["avg_pnl"]):
    ax.text(
        b.get_x() + b.get_width() / 2,
        b.get_height() + 2,
        f"${v:.0f}",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=TEXT,
        fontweight="bold",
    )
card_ax(ax)

# Panel 2 — Win rate
ax2 = fig.add_subplot(gs[0, 1])
bars2 = ax2.bar(range(5), wr_by_sent.values, color=PALETTE, width=0.6, zorder=3)
ax2.axhline(
    wr_by_sent.mean(),
    color=ACCENT,
    lw=1.2,
    ls="--",
    label=f"Avg {wr_by_sent.mean():.1f}%",
)
ax2.set_xticks(range(5))
ax2.set_xticklabels(["Ext.Fear", "Fear", "Neutral", "Greed", "Ext.Greed"], fontsize=7.5)
ax2.set_ylim(60, 95)
ax2.set_title(
    "Win Rate by Sentiment\n(Closed Trades)",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
ax2.set_ylabel("%", color=MUTED, fontsize=8)
ax2.legend(fontsize=7.5, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
for b, v in zip(bars2, wr_by_sent.values):
    ax2.text(
        b.get_x() + b.get_width() / 2,
        b.get_height() + 0.3,
        f"{v:.1f}%",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=TEXT,
        fontweight="bold",
    )
card_ax(ax2)

# Panel 3 — Volume
ax3 = fig.add_subplot(gs[0, 2])
bars3 = ax3.bar(range(5), vol_by_sent.values, color=PALETTE, width=0.6, zorder=3)
ax3.set_xticks(range(5))
ax3.set_xticklabels(["Ext.Fear", "Fear", "Neutral", "Greed", "Ext.Greed"], fontsize=7.5)
ax3.set_title(
    "Total Trade Volume\nby Sentiment (USD M)",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
ax3.set_ylabel("USD Millions", color=MUTED, fontsize=8)
for b, v in zip(bars3, vol_by_sent.values):
    ax3.text(
        b.get_x() + b.get_width() / 2,
        b.get_height() + 0.5,
        f"${v:.0f}M",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=TEXT,
    )
card_ax(ax3)

# Panel 4 — Long vs Short
ax4 = fig.add_subplot(gs[1, 0])
x = np.arange(5)
w = 0.35
if "Open Long" in ls_ratio.columns and "Open Short" in ls_ratio.columns:
    ax4.bar(
        x - w / 2, ls_ratio["Open Long"], w, label="Long", color="#27ae60", zorder=3
    )
    ax4.bar(
        x + w / 2, ls_ratio["Open Short"], w, label="Short", color="#c0392b", zorder=3
    )
ax4.set_xticks(x)
ax4.set_xticklabels(["Ext.Fear", "Fear", "Neutral", "Greed", "Ext.Greed"], fontsize=7.5)
ax4.set_title(
    "Long vs Short Positions\nby Sentiment",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
ax4.legend(fontsize=7.5, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
card_ax(ax4)

# Panel 5 — Cumulative PnL over time
ax5 = fig.add_subplot(gs[1, 1:])
daily_pnl = closed.groupby("date")["closed_pnl"].sum().reset_index().sort_values("date")
daily_pnl["date"] = pd.to_datetime(daily_pnl["date"])
daily_pnl["cum"] = daily_pnl["closed_pnl"].cumsum()
ax5.fill_between(daily_pnl["date"], daily_pnl["cum"], alpha=0.18, color=ACCENT)
ax5.plot(daily_pnl["date"], daily_pnl["cum"], color=ACCENT, lw=1.8, zorder=3)
ax5.set_title(
    "Cumulative Closed PnL — All Traders",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
ax5.set_ylabel("Cumulative USD", color=MUTED, fontsize=8)
ax5.xaxis.set_tick_params(rotation=30)
card_ax(ax5)
ax5.grid(axis="x", color=GRID, linewidth=0.4)

# Panel 6 — Top 10 traders
ax6 = fig.add_subplot(gs[2, 0:2])
t10 = trader_profiles.head(10).reset_index()
colors_t = ["#1e8449" if v > 0 else "#c0392b" for v in t10["total_pnl"]]
ax6.barh(
    t10["label"][::-1], (t10["total_pnl"] / 1000)[::-1], color=colors_t[::-1], zorder=3
)
ax6.set_xlabel("Total PnL (USD Thousands)", color=MUTED, fontsize=8)
ax6.set_title(
    "Top 10 Traders — Total Closed PnL",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
for i, (_, row) in enumerate(t10[::-1].iterrows()):
    ax6.text(
        max(row["total_pnl"] / 1000, 0) + 0.5,
        i,
        f"WR: {row['win_rate'] * 100:.0f}%  |  {int(row['n_trades'])} trades",
        va="center",
        fontsize=7,
        color=MUTED,
    )
card_ax(ax6)
ax6.grid(axis="x")
ax6.grid(axis="y", visible=False)

# Panel 7 — PnL distribution box
ax7 = fig.add_subplot(gs[2, 2])
plot_data = [
    closed[closed["sentiment"] == s]["closed_pnl"].clip(-2000, 5000).values
    for s in SENT_ORDER
]
bp = ax7.boxplot(
    plot_data,
    patch_artist=True,
    notch=False,
    medianprops=dict(color="white", lw=1.5),
    whiskerprops=dict(color=MUTED),
    capprops=dict(color=MUTED),
    flierprops=dict(marker=".", color=MUTED, alpha=0.3, markersize=2),
)
for patch, color in zip(bp["boxes"], PALETTE):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax7.set_xticks(range(1, 6))
ax7.set_xticklabels(["EF", "F", "N", "G", "EG"], fontsize=8)
ax7.set_title(
    "PnL Distribution\nby Sentiment (clipped)",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
ax7.set_ylabel("USD", color=MUTED, fontsize=8)
ax7.axhline(0, color=MUTED, lw=0.8, ls="--", alpha=0.5)
card_ax(ax7)

# Shared legend
legend_handles = [mpatches.Patch(color=SENT_COLORS[s], label=s) for s in SENT_ORDER]
fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=5,
    facecolor=CARD,
    edgecolor=GRID,
    labelcolor=TEXT,
    fontsize=8.5,
    bbox_to_anchor=(0.5, 0.01),
)

plt.savefig("chart1_main_dashboard.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✓ chart1_main_dashboard.png saved")


# ── CHART 2: Deep Dive ────────────────────────────────────────────────────────
fig2 = plt.figure(figsize=(20, 14), facecolor=BG)
fig2.suptitle(
    "Deep Dive: Trader Profiles, Sentiment Behaviour & Hidden Patterns",
    color=TEXT,
    fontsize=15,
    fontweight="bold",
    y=0.98,
)
gs2 = gridspec.GridSpec(
    2,
    3,
    figure=fig2,
    hspace=0.5,
    wspace=0.38,
    top=0.92,
    bottom=0.08,
    left=0.07,
    right=0.97,
)

# Heatmap: trader × sentiment avg PnL
ax_a = fig2.add_subplot(gs2[0, 0:2])
heat = (
    closed.groupby(["account", "sentiment"])["closed_pnl"]
    .mean()
    .unstack(fill_value=0)
    .reindex(columns=SENT_ORDER)
)
heat.index = ["…" + a[-6:].upper() for a in heat.index]
cmap_rg = mcolors.LinearSegmentedColormap.from_list(
    "rg", ["#c0392b", "#161b22", "#27ae60"]
)
im = ax_a.imshow(heat.values, aspect="auto", cmap=cmap_rg, vmin=-500, vmax=500)
ax_a.set_xticks(range(5))
ax_a.set_xticklabels(["Ext.Fear", "Fear", "Neutral", "Greed", "Ext.Greed"], fontsize=8)
ax_a.set_yticks(range(len(heat)))
ax_a.set_yticklabels(heat.index, fontsize=7)
ax_a.set_title(
    "Avg PnL per Trade — Each Trader × Sentiment\n(Red = Losses  |  Green = Gains)",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
cbar = plt.colorbar(im, ax=ax_a, fraction=0.03, pad=0.02)
cbar.ax.tick_params(colors=MUTED, labelsize=7)
cbar.set_label("Avg PnL (USD)", color=MUTED, fontsize=7)
ax_a.set_facecolor(CARD)
for sp in ax_a.spines.values():
    sp.set_edgecolor(GRID)

# Top coins by total PnL
ax_b = fig2.add_subplot(gs2[0, 2])
top_coins = (
    closed.groupby("coin")["closed_pnl"].sum().sort_values(ascending=False).head(10)
)
clrs_c = ["#27ae60" if v >= 0 else "#c0392b" for v in top_coins.values]
ax_b.barh(
    top_coins.index[::-1], top_coins.values[::-1] / 1000, color=clrs_c[::-1], zorder=3
)
ax_b.set_xlabel("Total PnL (USD K)", color=MUTED, fontsize=8)
ax_b.set_title(
    "Top 10 Coins\nby Total PnL", color=TEXT, fontsize=9, fontweight="bold", pad=8
)
card_ax(ax_b, grid_axis="x")
ax_b.grid(axis="y", visible=False)

# Monthly PnL coloured by avg FG score
ax_c = fig2.add_subplot(gs2[1, 0:2])
monthly_dt = monthly.copy()
monthly_dt["month_dt"] = monthly_dt["month"].dt.to_timestamp()
norm = plt.Normalize(0, 100)
cmap_fg = mcolors.LinearSegmentedColormap.from_list(
    "fg", ["#c0392b", "#e67e22", "#7f8c8d", "#27ae60", "#1e8449"]
)
for _, row in monthly_dt.iterrows():
    ax_c.bar(
        row["month_dt"],
        row["pnl"] / 1000,
        color=cmap_fg(norm(row["fg"])),
        width=25,
        zorder=3,
    )
sm = plt.cm.ScalarMappable(cmap=cmap_fg, norm=norm)
cbar2 = plt.colorbar(sm, ax=ax_c, fraction=0.02, pad=0.02)
cbar2.ax.tick_params(colors=MUTED, labelsize=7)
cbar2.set_label("Fear/Greed Score", color=MUTED, fontsize=7)
ax_c.axhline(0, color=MUTED, lw=0.8, ls="--", alpha=0.6)
ax_c.set_title(
    "Monthly Closed PnL — Coloured by Avg Sentiment Score",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
ax_c.set_ylabel("PnL (USD K)", color=MUTED, fontsize=8)
ax_c.xaxis.set_tick_params(rotation=30)
card_ax(ax_c)

# Win rate vs trade count scatter
ax_d = fig2.add_subplot(gs2[1, 2])
sc = ax_d.scatter(
    trader_profiles["n_trades"],
    trader_profiles["win_rate"] * 100,
    c=trader_profiles["total_pnl"],
    cmap=cmap_rg,
    vmin=-50000,
    vmax=50000,
    s=trader_profiles["n_trades"].apply(lambda x: max(20, x / 10)),
    alpha=0.85,
    zorder=3,
    edgecolors=GRID,
    lw=0.5,
)
ax_d.set_xlabel("Number of Trades", color=MUTED, fontsize=8)
ax_d.set_ylabel("Win Rate %", color=MUTED, fontsize=8)
ax_d.set_title(
    "Trader Profile:\nWin Rate vs Trade Count",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
cbar3 = plt.colorbar(sc, ax=ax_d, fraction=0.05, pad=0.02)
cbar3.ax.tick_params(colors=MUTED, labelsize=6)
cbar3.set_label("Total PnL", color=MUTED, fontsize=6)
card_ax(ax_d)
ax_d.grid(axis="both", color=GRID, linewidth=0.5)

plt.savefig("chart2_deep_dive.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✓ chart2_deep_dive.png saved")


# ── CHART 3: Strategy Insights ────────────────────────────────────────────────
fig3 = plt.figure(figsize=(20, 12), facecolor=BG)
fig3.suptitle(
    "Strategy Insights: Contrarian Signals, Leverage & Market Timing",
    color=TEXT,
    fontsize=15,
    fontweight="bold",
    y=0.98,
)
gs3 = gridspec.GridSpec(
    2,
    3,
    figure=fig3,
    hspace=0.5,
    wspace=0.38,
    top=0.92,
    bottom=0.08,
    left=0.07,
    right=0.97,
)

# Avg trade size by sentiment
ax_s1 = fig3.add_subplot(gs3[0, 0])
size_sent = df.groupby("sentiment")["size_usd"].mean().reindex(SENT_ORDER)
bars_s = ax_s1.bar(
    range(5), size_sent.values / 1000, color=PALETTE, width=0.6, zorder=3
)
ax_s1.set_xticks(range(5))
ax_s1.set_xticklabels(["EF", "F", "N", "G", "EG"], fontsize=8)
ax_s1.set_ylabel("Avg Size (USD K)", color=MUTED, fontsize=8)
ax_s1.set_title(
    "Avg Trade Size\nby Sentiment", color=TEXT, fontsize=9, fontweight="bold", pad=8
)
for b, v in zip(bars_s, size_sent.values / 1000):
    ax_s1.text(
        b.get_x() + b.get_width() / 2,
        b.get_height() + 0.2,
        f"${v:.1f}K",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=TEXT,
    )
card_ax(ax_s1)

# Contrarian: trader PnL in Extreme Fear
ax_s2 = fig3.add_subplot(gs3[0, 1])
ef_by_trader_sorted = ef_by_trader.reset_index()
clrs_ef = ["#27ae60" if v >= 0 else "#c0392b" for v in ef_by_trader_sorted["pnl"]]
ax_s2.barh(
    ef_by_trader_sorted["label"][::-1],
    ef_by_trader_sorted["pnl"][::-1] / 1000,
    color=clrs_ef[::-1],
    zorder=3,
)
ax_s2.axvline(0, color=MUTED, lw=0.8)
ax_s2.set_xlabel("PnL (USD K)", color=MUTED, fontsize=8)
ax_s2.set_title(
    "Trader PnL During\nExtreme Fear Periods",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
card_ax(ax_s2, grid_axis="x")
ax_s2.grid(axis="y", visible=False)

# Long/Short % mix
ax_s3 = fig3.add_subplot(gs3[0, 2])
if "Open Long" in ls_ratio.columns and "Open Short" in ls_ratio.columns:
    total_ls = ls_ratio.sum(axis=1)
    long_pct = ls_ratio["Open Long"] / total_ls * 100
    short_pct = ls_ratio["Open Short"] / total_ls * 100
    ax_s3.bar(
        range(5), long_pct.values, label="Long %", color="#27ae60", alpha=0.85, zorder=3
    )
    ax_s3.bar(
        range(5),
        short_pct.values,
        bottom=long_pct.values,
        label="Short %",
        color="#c0392b",
        alpha=0.85,
        zorder=3,
    )
    ax_s3.axhline(50, color=MUTED, lw=0.9, ls="--", alpha=0.7)
ax_s3.set_xticks(range(5))
ax_s3.set_xticklabels(["EF", "F", "N", "G", "EG"], fontsize=8)
ax_s3.set_ylabel("%", color=MUTED, fontsize=8)
ax_s3.set_ylim(0, 100)
ax_s3.set_title(
    "Long vs Short Mix\n(% of New Positions)",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
ax_s3.legend(fontsize=7.5, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
card_ax(ax_s3)

# 30-day rolling win rate vs FG
ax_s4 = fig3.add_subplot(gs3[1, 0:2])
daily_stats["date_dt"] = pd.to_datetime(daily_stats["date"])
ax_s4b = ax_s4.twinx()
ax_s4b.fill_between(
    daily_stats["date_dt"], daily_stats["fg"], alpha=0.12, color="#f0c040"
)
ax_s4b.plot(
    daily_stats["date_dt"], daily_stats["fg"], color="#f0c040", lw=0.8, alpha=0.6
)
ax_s4b.set_ylabel("Fear/Greed Score", color="#f0c040", fontsize=8)
ax_s4b.tick_params(colors="#f0c040", labelsize=7)
ax_s4b.set_ylim(0, 100)
ax_s4.plot(
    daily_stats["date_dt"],
    daily_stats["rolling_wr"] * 100,
    color=ACCENT,
    lw=1.8,
    zorder=4,
    label="30d Rolling Win Rate",
)
ax_s4.axhline(50, color=MUTED, lw=0.8, ls="--", alpha=0.5)
ax_s4.set_ylabel("Win Rate %", color=MUTED, fontsize=8)
ax_s4.set_title(
    "30-Day Rolling Win Rate vs Fear/Greed Index",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
ax_s4.legend(
    fontsize=7.5, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, loc="lower left"
)
ax_s4.xaxis.set_tick_params(rotation=30)
card_ax(ax_s4)
ax_s4.grid(axis="both", color=GRID, lw=0.4)
ax_s4b.set_facecolor(CARD)

# Avg win vs avg loss by sentiment
ax_s5 = fig3.add_subplot(gs3[1, 2])
ax_s5.bar(
    np.arange(5) - 0.175,
    win_avg.values,
    0.35,
    label="Avg Win",
    color="#27ae60",
    zorder=3,
)
ax_s5.bar(
    np.arange(5) + 0.175,
    loss_avg.values,
    0.35,
    label="Avg Loss",
    color="#c0392b",
    zorder=3,
)
ax_s5.set_xticks(range(5))
ax_s5.set_xticklabels(["EF", "F", "N", "G", "EG"], fontsize=8)
ax_s5.axhline(0, color=MUTED, lw=0.8)
ax_s5.set_ylabel("USD", color=MUTED, fontsize=8)
ax_s5.set_title(
    "Avg Win vs Avg Loss\nby Sentiment",
    color=TEXT,
    fontsize=9,
    fontweight="bold",
    pad=8,
)
ax_s5.legend(fontsize=7.5, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
card_ax(ax_s5)

plt.savefig("chart3_strategy.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✓ chart3_strategy.png saved")


# ── FINAL SUMMARY PRINTOUT ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  ANALYSIS COMPLETE — KEY FINDINGS")
print("=" * 70)

total_pnl = closed["closed_pnl"].sum()
overall_wr = closed["win"].mean() * 100
total_vol = df["size_usd"].sum() / 1e9

print(f"\n  Total Closed PnL:     ${total_pnl:>12,.0f}")
print(f"  Overall Win Rate:     {overall_wr:>11.1f}%")
print(f"  Total Volume:         ${total_vol:>11.2f}B")
print(f"  Unique Traders:       {df['account'].nunique():>12,}")
print(f"  Unique Coins Traded:  {df['coin'].nunique():>12,}")
print(f"  Total Trade Count:    {len(df):>12,}")
print(f"  Closed Trade Count:   {len(closed):>12,}")

print(
    f"\n  Best Sentiment (Win Rate):  Extreme Greed  {wr_by_sent['Extreme Greed']:.1f}%"
)
print(f"  Worst Sentiment (Win Rate): Extreme Fear   {wr_by_sent['Extreme Fear']:.1f}%")
print(
    f"  Best Sentiment (Avg PnL):   Extreme Greed  ${pnl_by_sent['avg_pnl']['Extreme Greed']:.0f}"
)
print(f"  Highest Volume Sentiment:   Fear           ${vol_by_sent['Fear']:.0f}M")
print(f"  FG × Daily WR Correlation:  r = {corr:.3f}")
print(f"  FG × Monthly PnL Corr:      r = {monthly_corr:.3f}")

print("\n  Charts exported:")
print("    chart1_main_dashboard.png")
print("    chart2_deep_dive.png")
print("    chart3_strategy.png")
print("\n" + "=" * 70)
