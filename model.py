import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import warnings
import os

warnings.filterwarnings("ignore")

# ==========================================
# 1. Configuration
# ==========================================
TICKER = "NVDA"
START_DATE = "2020-01-01"
END_DATE = "2024-06-01"

# RELATIVE PATH )
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE_PATH = os.path.join(BASE_DIR, 'data', 'trends_data.csv')

# ==========================================
# 2. Data Loading & Pre-Processing
# ==========================================
def load_data():
    print(f"--- Ingesting Market Data: {TICKER} ---")
    stock_df = yf.download(TICKER, start=START_DATE, end=END_DATE, interval='1wk', progress=False)
    if isinstance(stock_df.columns, pd.MultiIndex): stock_df = stock_df.xs(TICKER, axis=1, level=1)
    stock_df = stock_df[['Volume', 'Close']].fillna(method='ffill')

    print(f"--- Ingesting Alternative Data: Google Trends ---")
    if not os.path.exists(CSV_FILE_PATH):
        print(f"!! CRITICAL ERROR: File not found at {CSV_FILE_PATH}")
        return None, None
        
    trends_df = pd.read_csv(CSV_FILE_PATH, parse_dates=['Date'], index_col='Date')
    
    # Align frequencies (Weekly-Friday)
    df = pd.merge(
        stock_df.resample('W-FRI').agg({'Volume': 'sum', 'Close': 'last'}),
        trends_df.resample('W-FRI').mean(),
        left_index=True, right_index=True
    )
    return df.dropna()

# ==========================================
# 3. Quantitative Model (HP Filter + PCA)
# ==========================================
def run_quant_model(df):
    print("--- Executing Signal Processing Pipeline ---")
    
    # 1. Feature Selection: Isolate keyword columns
    keywords = [c for c in df.columns if c not in ['Volume', 'Close']]
    
    # 2. Hodrick-Prescott Filter: Isolate Cyclical Component (Alpha) from Trend (Beta)
    # Lambda=14400 is standard for weekly financial data smoothing
    cycle_df = pd.DataFrame(index=df.index)
    for kw in keywords:
        cycle, trend = sm.tsa.filters.hpfilter(df[kw], 14400)
        cycle_df[kw] = cycle

    # 3. Dimensionality Reduction (PCA)
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(cycle_df)
    
    pca = PCA(n_components=1)
    df['Alpha_Signal'] = pca.fit_transform(scaled_data)
    
    # 4. Factor Loadings extraction (for reporting)
    loadings = pd.DataFrame(pca.components_.T, index=keywords, columns=['Weight'])
    loadings['Abs_Weight'] = loadings['Weight'].abs()
    
    # 5. Rolling Performance Metrics
    window = 12 # 1 Quarter
    df['Rolling_IC'] = df['Alpha_Signal'].rolling(window=window).corr(df['Volume'])
    
    return df, loadings, pca.explained_variance_ratio_[0]

# ==========================================
# 4. Institutional Reporting & Visualization
# ==========================================
def generate_comprehensive_report(df, loadings, variance):
    # --- A. Statistics Calculation ---
    avg_ic = df['Rolling_IC'].mean()
    ic_std = df['Rolling_IC'].std()
    ir = avg_ic / ic_std if ic_std != 0 else 0
    max_ic = df['Rolling_IC'].max()
    
    # Regime Analysis: Defined as Correlation > 0.5 (Strong Conviction)
    strong_regime = df[df['Rolling_IC'] > 0.5]
    pct_regime = (len(strong_regime) / len(df)) * 100
    avg_ic_regime = strong_regime['Rolling_IC'].mean()

    # --- B. Console Report ---
    print("\n" + "="*55)
    print(f"   QUANTITATIVE FACTOR ANALYSIS: {TICKER} LIQUIDITY")
    print("="*55)
    print(f"MODEL SPECIFICATION")
    print(f"   Signal Architecture:     HP-Filter (Lambda=14400) -> PCA (PC1)")
    print(f"   Explained Variance:      {variance:.2%} (Latent Factor Dominance)")
    print("-" * 55)
    print(f"1. PREDICTIVE POWER (Global)")
    print(f"   Information Coefficient (IC): {avg_ic:.4f}")
    print(f"   Information Ratio (IR):       {ir:.4f}  (Target > 1.0)")
    print(f"   Peak Correlation:             {max_ic:.4f}")
    print("-" * 55)
    print(f"2. REGIME ANALYSIS (High Conviction > 0.5)")
    print(f"   Time in Regime:               {pct_regime:.1f}%")
    print(f"   Avg IC in Regime:             {avg_ic_regime:.4f}")
    print("="*55 + "\n")

    # --- C. Visualization Deck ---
    sns.set_style("whitegrid")
    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(3, 1, height_ratios=[2, 2, 1.5])

    # Plot 1: Price vs. Alpha Signal (Visual Proof)
    ax1 = fig.add_subplot(gs[0])
    ax1.set_title(f'Figure 1: {TICKER} Price Action vs. Alternative Data Signal (Normalized)', fontweight='bold')
    color = 'tab:blue'
    ax1.set_ylabel('Stock Price ($)', color=color, fontweight='bold')
    ax1.plot(df.index, df['Close'], color=color, linewidth=1.5, label='Price')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.5)

    ax1_twin = ax1.twinx()
    color = '#d62728' # Professional Red
    ax1_twin.set_ylabel('Latent Demand Factor (Z-Score)', color=color, fontweight='bold')
    ax1_twin.plot(df.index, df['Alpha_Signal'], color=color, linestyle='--', linewidth=1.5, label='Search Signal')
    ax1_twin.tick_params(axis='y', labelcolor=color)
    
    # Legend Handling
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='upper left')

    # Plot 2: Rolling Information Coefficient (Stability)
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.set_title('Figure 2: Signal Stability (12-Week Rolling IC)', fontweight='bold')
    ax2.plot(df.index, df['Rolling_IC'], color='purple', linewidth=2)
    
    # Thresholds
    ax2.axhline(0.5, color='green', linestyle='--', alpha=0.8, label='High Conviction Threshold (0.5)')
    ax2.axhline(0, color='black', linewidth=1)
    
    # Fill "Alpha" Zones
    ax2.fill_between(df.index, df['Rolling_IC'], 0.5, where=(df['Rolling_IC'] >= 0.5), 
                     color='green', alpha=0.15, label='Alpha Regime')
    ax2.set_ylabel('Correlation Coefficient')
    ax2.legend(loc='lower right')

    # Plot 3: Factor Loadings (Explainability)
    ax3 = fig.add_subplot(gs[2])
    # Get top 8 drivers
    top_drivers = loadings.sort_values('Abs_Weight', ascending=False).head(8)
    # Color logic: Green if positive, Red if negative
    colors = ['#2ca02c' if x > 0 else '#d62728' for x in top_drivers['Weight']]
    
    sns.barplot(x=top_drivers['Weight'], y=top_drivers.index, palette=colors, ax=ax3)
    ax3.set_title('Figure 3: PCA Factor Loadings (Top Signal Drivers)', fontweight='bold')
    ax3.set_xlabel('Weight Contribution to Signal')
    ax3.axvline(0, color='black', linewidth=1)

    plt.tight_layout()
    plt.show()

# ==========================================
# Execution
# ==========================================
if __name__ == "__main__":
    data = load_data()
    if data is not None:
        final_df, loadings_df, exp_var = run_quant_model(data)
        generate_comprehensive_report(final_df, loadings_df, exp_var)