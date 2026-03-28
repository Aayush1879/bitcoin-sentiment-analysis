# bitcoin-sentiment-analysis[README (3).md](https://github.com/user-attachments/files/26325383/README.3.md)
# Bitcoin Trader Performance vs Market Sentiment

Analysis of **211,218 on-chain trades** from Hyperliquid crossed with the Bitcoin Fear/Greed Index to answer one question: *do traders perform better when the market is fearful or greedy?*

---

## What This Project Does

```
historical_data.csv          fear_greed_index.csv
  (211K trades)                 (daily sentiment)
        │                              │
        └──────────── merge on date ───┘
                           │
                    analysis.py
                           │
          ┌────────────────┼────────────────┐
          │                │                │
   chart1_main       chart2_deep      chart3_strategy
   _dashboard.png    _dive.png        .png
          │                │                │
          └────────────────┼────────────────┘
                           │
                  generate_report.py
                           │
              bitcoin_sentiment_report.pdf
```

---

## Key Findings

| Sentiment | Win Rate | Avg PnL/Trade | Volume |
|-----------|----------|---------------|--------|
| Extreme Fear | 76.2% | $71 | $114M |
| Fear | 87.3% | $113 | $483M |
| Neutral | 82.4% | $71 | $180M |
| Greed | 76.9% | $85 | $289M |
| Extreme Greed | **89.2%** | **$130** | $124M |

- **Extreme Greed** = best win rate and highest avg profit per trade
- **Fear** = highest volume — traders are most active when they should be cautious
- **December 2024** generated $3M in a single month (post-election euphoria)
- Traders go **68% long during Extreme Fear** — buying dips, not panic selling

---

## Project Structure

```
bitcoin-analysis/
├── analysis.py                      # Main analysis pipeline (run this first)
├── generate_report.py               # Builds the PDF report
├── bitcoin_sentiment_dashboard.html # Interactive browser dashboard
├── bitcoin_sentiment_report.pdf     # Final report
├── chart1_main_dashboard.png        # 9-panel overview chart
├── chart2_deep_dive.png             # Trader heatmap + monthly breakdown
├── chart3_strategy.png              # Strategy signals + rolling win rate
└── data/
    ├── fear_greed_index.csv         # Included — 2,644 daily sentiment readings
    └── historical_data.csv          # Download separately (46MB — link below)
```

---

## Setup & Run

**1. Download the large data file**

The trading data is too large for GitHub. Download it here and place it in the `data/` folder:

> [historical_data.csv — Google Drive](https://drive.google.com/file/d/1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs/view)

**2. Install dependencies**

```bash
pip install pandas numpy matplotlib seaborn reportlab
```

**3. Run the analysis**

```bash
python analysis.py
```

Prints all stats to the terminal and saves the 3 chart PNGs.

**4. Generate the PDF report**

```bash
python generate_report.py
```

Produces `bitcoin_sentiment_report.pdf` — an 8-section report with all charts embedded.

**5. Open the dashboard**

Just double-click `bitcoin_sentiment_dashboard.html` — opens in any browser, no server needed.

---

## Analysis Pipeline

```
Phase 1 — Data Cleaning
  Load CSVs → parse dates → merge on date → rename columns
  → filter closed trades → check outliers

Phase 2 — Sentiment Performance
  PnL by sentiment → win rate → volume → long/short split

Phase 3 — Hidden Patterns
  Trade size as leverage proxy → contrarian traders in Extreme Fear
  → trader profiles → correlation (FG score vs win rate)

Phase 4 — Charts
  3 × multi-panel PNG dashboards saved to disk
```

---

## Dataset

| File | Rows | Source |
|------|------|--------|
| `historical_data.csv` | 211,224 | Hyperliquid DEX (on-chain) |
| `fear_greed_index.csv` | 2,644 | Alternative.me API |

Period covered: **December 2023 – May 2025**

---

## Dependencies

| Library | Purpose |
|---------|---------|
| pandas | Data loading, cleaning, groupby aggregations |
| numpy | Numerical operations |
| matplotlib | All chart generation |
| seaborn | Chart styling |
| reportlab | PDF report generation |
