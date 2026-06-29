import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
from IPython.core.pylabtools import figsize
from fontTools.misc.cython import returns
from datetime import datetime, timedelta
matplotlib.use('Agg')
import matplotlib.pyplot as pltty
import seaborn as sns
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from matplotlib.lines import Line2D
import yfinance as yf
import warnings
import io
warnings.filterwarnings('ignore')
st.set_page_config(page_title="Monte Carlo Risk Dashboard",page_icon="📈",layout="wide")
st.title("📈 Monte Carlo Risk Dashboard")
st.caption("Regime-aware market stress analysis using real historical data.")

INIT_PRICE= 100
VAR_CONF= 0.99
N_REGIMES= 3
REGIME_NAMES= ['Bear', 'Sideways', 'Bull']
REGIME_COLORS= ['crimson', 'darkorange', 'steelblue']
FEATURE_NAMES= ['Volatility', 'Mean Return', 'Skewness', 'Worst Day','Best Day', 'Sharpe', 'Shock Count', 'Early Drawdown']
EARLY_DAYS=60
STRESS_THRESH= -0.1

@st.cache_data(show_spinner=False)
def build_windowed_dataset(ticker, start_str,end_str,step_size,window =252):
    data= yf.download(ticker, start=start_str, end=end_str, auto_adjust=True, progress=False)
    if data.empty:
        return None
    prices = data['Close'].squeeze()
    log_returns = np.log(prices / prices.shift(1)).dropna().values

    total = len(log_returns)
    paths_list = []

    for start in range(0, total - window, step_size):   # step ~1 month
        seg = log_returns[start: start + window]
        paths_list.append(seg)

    windows = np.array(paths_list)

    paths = np.zeros((len(windows), window + 1))
    paths[:, 0] = INIT_PRICE
    for i, w in enumerate(windows):
        paths[i, 1:] = INIT_PRICE * np.exp(np.cumsum(w))

    return paths

def value_at_risk(returns, conf=VAR_CONF):
    return np.percentile(returns, (1 - conf) * 100)


def max_drawdown(path):
    roll_max = np.maximum.accumulate(path)
    return ((path - roll_max) / roll_max).min()

def extract_early_features(paths, EARLY_DAYS):
    features = []
    for path in paths:
        early = path[:EARLY_DAYS]
        dr = np.diff(np.log(early))

        vol       = np.std(dr)
        mean_ret  = np.mean(dr)
        skewness  = pd.Series(dr).skew()
        worst_day = np.min(dr)
        best_day  = np.max(dr)
        sharpe    = mean_ret / vol if vol > 0 else 0
        shocks    = np.sum(np.abs(dr) > 2 * vol)
        early_dd  = max_drawdown(early)

        features.append([vol, mean_ret, skewness, worst_day,
                         best_day, sharpe, shocks, early_dd])

    return np.array(features)

def detect_regimes(paths):
    reg_feats = []
    for path in paths:
        dr = np.diff(np.log(path))
        reg_feats.append([
            np.sum(dr),                          # cumulative log return
            np.std(dr) * np.sqrt(252),           # annualised vol
            pd.Series(dr).skew()                 # skewness
        ])

    reg_feats = np.array(reg_feats)
    scaled    = StandardScaler().fit_transform(reg_feats)

    raw_labels = KMeans(n_clusters=N_REGIMES, random_state=42,
                        n_init=10).fit_predict(scaled)

    # remap so 0 = lowest return (Bear), 2 = highest return (Bull)
    avg_ret = [reg_feats[raw_labels == r, 0].mean() for r in range(N_REGIMES)]
    order   = np.argsort(avg_ret)          # ascending
    remap   = {old: new for new, old in enumerate(order)}
    labels  = np.array([remap[r] for r in raw_labels])

    return labels, reg_feats

def compute_regime_thresholds(drawdowns, regime_labels, multiplier=1.5):
    thresholds = {}
    for rid, rname in enumerate(REGIME_NAMES):
        mask = regime_labels == rid
        regime_dd = drawdowns[mask]
        mu  = regime_dd.mean()
        std = regime_dd.std()
        # stressed = worse than mean by 1.5 standard deviations
        thresholds[rname] = mu - multiplier * std
        print(f"{rname}: threshold = {thresholds[rname]:.2%}  "
              f"(mean DD={mu:.2%}, std={std:.2%})")
    return thresholds

def classify_per_regime(paths, regime_labels, thresholds, EARLY_DAYS):
    report_lines=[]
    X_all = extract_early_features(paths, EARLY_DAYS)

    results = {}

    for rid, rname in enumerate(REGIME_NAMES):
        idx = np.where(regime_labels == rid)[0]
        X_r = X_all[idx]

        # label each window using this regime's own threshold
        y_r = (np.array([max_drawdown(paths[i]) for i in idx])
               < thresholds[rname]).astype(int)

        n_stress = y_r.sum()
        report_lines.append(f":**{rname}**: {len(idx)} windows,{n_stress} stressed ({y_r.mean()*100:.1f}%)" )
        if len(y_r) < 20 or len(np.unique(y_r)) < 2:
            report_lines.append(f"**{rname}** → ⚠️ skipped (single class or too few windows)")
            results[rname]= None
            continue

        split = int(0.7 * len(X_r))
        X_tr, X_te = X_r[:split], X_r[split:]
        y_tr, y_te = y_r[:split], y_r[split:]
        if len(np.unique(y_tr))<2:
            report_lines.append(f"**{rname}**→ ⚠️ skipped (training set has only one class)")
            results[rname]= None
            continue

        if len(np.unique(y_te)) < 2:
            report_lines.append(f"**{rname}** → ⚠️ skipped (test set has only one class)")

            results[rname] = None
            continue

        clf = RandomForestClassifier(n_estimators=200,
                                     class_weight='balanced',
                                     random_state=42)
        clf.fit(X_tr, y_tr)

        y_prob = clf.predict_proba(X_te)[:, 1]
        auc    = roc_auc_score(y_te, y_prob)
        fpr, tpr, _ = roc_curve(y_te, y_prob)

        report_lines.append(f"**{rname}** → ✅ AUC: **{auc:.3f}**")


        results[rname] = {
            'auc': auc,
            'fpr': fpr,
            'tpr': tpr,
            'importances': clf.feature_importances_
        }

    # y_all on global threshold — used only for summary pct in main
    y_all = (np.array([max_drawdown(p) for p in paths])
             < STRESS_THRESH).astype(int)

    return results, y_all, report_lines

#@st.cache_data(show_spinner=False)
def build_dashboard(paths, ticker, regime_labels, regime_results, drawdowns, terminal_returns, var_99, cvar_99, mean_dd, worst_dd, y_all, thresholds):
    NUM_PATHS= len(paths)
    terminal_prices= paths[:,-1]
    real_mu= terminal_returns.mean()
    real_sigma= terminal_returns.std()
    pct_stressed=y_all.mean()*100

    fig= plt.figure(figsize=(16,14))
    fig.suptitle(f'Monte Carlo Risk Dashboard- {ticker.upper()}',fontsize=16, fontweight='bold',y=0.98)
    # Panel 1: price paths coloured by regime
    ax1 = fig.add_subplot(3, 2, 1)
    for i in range(min(200, NUM_PATHS)):
        ax1.plot(paths[i], lw=0.5, alpha=0.35,
                 color=REGIME_COLORS[regime_labels[i]])
    legend_els = [Line2D([0], [0], color=c, lw=1.5, label=n)
                  for c, n in zip(REGIME_COLORS, REGIME_NAMES)]
    ax1.legend(handles=legend_els, fontsize=8)
    ax1.set_title('Price Paths by Market Regime')
    ax1.set_xlabel('Trading Day')
    ax1.set_ylabel('Price')

    # Panel 2: terminal price distribution
    ax2 = fig.add_subplot(3, 2, 2)
    ax2.hist(terminal_prices, bins=60, color='steelblue',
             edgecolor='white', alpha=0.8)
    ax2.axvline(INIT_PRICE, color='black', lw=1.5,
                linestyle='--', label='Initial Price')
    ax2.axvline(np.percentile(terminal_prices, 1), color='crimson',
                lw=1.5, label='1st percentile')
    ax2.set_title('Terminal Price Distribution')
    ax2.set_xlabel('Price at T=252')
    ax2.set_ylabel('Frequency')
    ax2.legend()

    # Panel 3: return distribution with VaR/CVaR
    ax3 = fig.add_subplot(3, 2, 3)
    ax3.hist(terminal_returns, bins=60, color='mediumseagreen',
             edgecolor='white', alpha=0.8, density=True)
    x = np.linspace(terminal_returns.min(), terminal_returns.max(), 300)
    ax3.plot(x, norm.pdf(x, real_mu, real_sigma),
             'k--', lw=1.5, label='Normal fit')
    ax3.axvline(var_99, color='orange', lw=2,
                label=f'VaR 99%: {var_99:.2%}')
    ax3.axvline(cvar_99, color='crimson', lw=2,
                label=f'CVaR 99%: {cvar_99:.2%}')
    ax3.set_title('Return Distribution with Risk Thresholds')
    ax3.set_xlabel('Annual Return')
    ax3.set_ylabel('Density')
    ax3.legend(fontsize=8)

    # Panel 4: regime composition + stress rate
    ax4 = fig.add_subplot(3, 2, 4)
    counts = [np.sum(regime_labels == r) for r in range(N_REGIMES)]
    stress_rates = [(drawdowns[regime_labels == r] < thresholds[n]).mean() * 100
                    for r,n in enumerate(REGIME_NAMES)]
    x_pos = np.arange(N_REGIMES)
    ax4.bar(x_pos, counts, color=REGIME_COLORS, alpha=0.8, edgecolor='white')
    ax4b = ax4.twinx()
    ax4b.plot(x_pos, stress_rates, 'ko--', lw=1.5, label='Stress rate %')
    ax4b.set_ylabel('Stress Rate (%)')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(REGIME_NAMES)
    ax4.set_title('Regime Distribution & Stress Rate')
    ax4.set_ylabel('Window Count')
    ax4b.legend(fontsize=8)

    # Panel 5: feature importances for best-AUC regime
    ax5 = fig.add_subplot(3, 2, 5)
    best_name, best_auc = None, -1
    for name, res in regime_results.items():
        if res is not None and res['auc'] > best_auc:
            best_auc, best_name = res['auc'], name

    if best_name:
        imp = regime_results[best_name]['importances']
        sidx = np.argsort(imp)
        ax5.barh([FEATURE_NAMES[i] for i in sidx],
                 imp[sidx], color='steelblue')
        ax5.set_title(f'Feature Importance — {best_name} Regime '
                      f'(AUC = {best_auc:.3f})')
        ax5.set_xlabel('Importance')

    # Panel 6: per-regime ROC curves
    ax6 = fig.add_subplot(3, 2, 6)
    for rname, color in zip(REGIME_NAMES, REGIME_COLORS):
        res = regime_results.get(rname)
        if res is not None:
            ax6.plot(res['fpr'], res['tpr'], color=color, lw=2,
                     label=f'{rname}  AUC={res["auc"]:.3f}')
    ax6.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    ax6.set_title('ROC Curves by Regime')
    ax6.set_xlabel('False Positive Rate')
    ax6.set_ylabel('True Positive Rate')
    ax6.legend(fontsize=8)

    # summary box
    regime_breakdown = '  |  '.join(
        f'{n}: {np.sum(regime_labels == i)}'
        for i, n in enumerate(REGIME_NAMES)
    )
    summary = (
        f"Paths: {NUM_PATHS}   μ={real_mu:.2%}   σ={real_sigma:.2%}   "
        f"Stress threshold: {STRESS_THRESH:.0%}\n"
        f"VaR 99%: {var_99:.2%}   CVaR 99%: {cvar_99:.2%}   "
        f"Mean DD: {mean_dd:.2%}   Worst DD: {worst_dd:.2%}\n"
        f"Stressed paths: {pct_stressed:.1f}%   |   {regime_breakdown}"
    )
    fig.text(0.5, 0.01, summary, ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout(rect=[0, 0.07, 1, 0.96])
    return fig

def run_analysis(ticker, start_str,end_str, step_size, threshold_mult, early_days):
    paths= build_windowed_dataset(ticker, start_str,end_str, step_size)
    if paths is None or len(paths)< 30:
        return None
    terminal_prices= paths[:,-1]
    terminal_returns= (terminal_prices- INIT_PRICE)/ INIT_PRICE
    var_99= value_at_risk(terminal_returns)
    cvar_99= terminal_returns[terminal_returns<= var_99].mean()
    drawdowns= np.array([max_drawdown(p) for p in paths])
    mean_dd= drawdowns.mean()
    worst_dd= drawdowns.min()

    regime_labels,_= detect_regimes(paths)
    thresholds= compute_regime_thresholds(drawdowns, regime_labels, threshold_mult)
    regime_results, y_all, report_lines= classify_per_regime(paths, regime_labels, thresholds, early_days)

    return{
        'paths': paths,
        'terminal_returns': terminal_returns,
        'var_99': var_99,
        'cvar_99': cvar_99,
        'drawdowns': drawdowns,
        'mean_dd': mean_dd,
        'worst_dd': worst_dd,
        'regime_labels': regime_labels,
        'thresholds': thresholds,
        'regime_results': regime_results,
        'y_all': y_all,
        'report_lines': report_lines
    }

st.sidebar.title("Configuration")
st.sidebar.markdown("----")

ticker= st.sidebar.text_input(
    "Ticker Symbol", value="^NSEI", help="Any Yahoo finance ticker:(Examples: ^NSEI · ^GSPC · AAPL · RELIANCE.NS · BTC-USD · ^FTSE")
ticker2= st.sidebar.text_input("Second Ticker (optional)", value="", help="Leave blank for single ticker analysis.")

#period=st.sidebar.selectbox("Period selection:", options=["5y","10y","15y"], index=1)
date_mode= st.sidebar.radio("Date Selection",options=["Preset Period","Custom Range"], horizontal=True)
if date_mode== "Preset Period":
    period_choice = st.sidebar.selectbox("Period selection:", options=["5y", "10y", "15y"], index=1)
    end_dt= datetime.today()
    days_map={'5y':5*365,'10y':10*365,'15y':15*365}
    start_str= (end_dt - timedelta(days=days_map[period_choice])).strftime('%Y-%m-%d')
    end_str = end_dt.strftime('%Y-%m-%d')
    start_date, end_date= None, None
else:
    start_str = str(st.sidebar.date_input("Start date", value=pd.Timestamp("2015-01-01")))
    end_str = str(st.sidebar.date_input("End date", value=pd.Timestamp("today")))
step_size=st.sidebar.slider("Window Step Size in days :",min_value=5, max_value=30, value=10)
threshold_mult= st.sidebar.slider("Stress Threshold Multiplier :", min_value=0.5, max_value=2.0, value=1.5, step=0.1)
early_days=st.sidebar.slider("Early warning window in days :", min_value =20, max_value=90, value=60)
st.sidebar.markdown("----")
run_button= st.sidebar.button( "▶  Run Analysis",
    type="primary",
    use_container_width=True)

if not run_button:
    st.info("Configure parameters.")
    st.stop()
#pipieline
with st.spinner(f"Running analysis for {ticker}..."):
    result= run_analysis(ticker, start_str,end_str, step_size, threshold_mult, early_days)
if result is None:
    st.error("Not enough data. Try longer period or shorter step size.")
    st.stop()
results={ticker: result}

if ticker2.strip():
    with st.spinner(f"Running analysis for {ticker2}..."):
        result2= run_analysis(ticker2, start_str,end_str, step_size, threshold_mult, early_days)
    if result2 is not None:
        results[ticker2]=result2
    else:
        st.warning(f"Could not analyse {ticker2}, showing single ticker only.")

tabs= st.tabs(list(results.keys()))
for tab, (t,r) in zip(tabs, results.items()):
    with tab:
        NUM_PATHS= len(r['paths'])
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Windows", str(len(r['paths'])))
        c2.metric("VaR 99%", f"{r['var_99']:.2%}")
        c3.metric("CVaR 99%", f"{r['cvar_99']:.2%}")
        c4.metric("Mean Drawdown", f"{r['mean_dd']:.2%}")
        c5.metric("Worst Drawdown", f"{r['worst_dd']:.2%}")

        st.markdown("----")
        with st.spinner("Building dashboard..."):
            fig = build_dashboard(r['paths'], t, r['regime_labels'], r['regime_results'],
                                  r['drawdowns'], r['terminal_returns'], r['var_99'],
                                  r['cvar_99'], r['mean_dd'], r['worst_dd'],
                                  r['y_all'], r['thresholds'])
            buf=io.BytesIO()
            fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            buf.seek(0)
            st.pyplot(fig)
            plt.close(fig)
            st.download_button(
                label=f"Download {t} Dashboard", data= buf, file_name=f"{t}_risk_dashboard.png",mime='image/png', key=f"download_{t}"
            )
        with st.expander("Classifier Report", expanded=False):
            for line in r['report_lines']:
                st.markdown(line)
            st.markdown("---")
            st.markdown("**Per-regime stress thresholds:**")
            for rname, thresh in r['thresholds'].items():
                st.text(f"{rname}: {thresh:.2%}")

if len(results)==2:
    st.markdown("---")
    st.subheader("Return Correlation")
    tickers_list= list(results.keys())
    with st.spinner('Computing correlation...'):
        price_data={}
        for t in tickers_list:
            df=yf.download(t, start=start_str, end=end_str, auto_adjust=True, progress=False)
            price_data[t]=np.log(
                df['Close'].squeeze()/df['Close'].squeeze().shift(1)
            ).dropna()

        returns_df= pd.DataFrame(price_data).dropna()
        corr_matrix= returns_df.corr()
    fig_corr, ax=plt.subplots(figsize=(5,4))
    sns.heatmap(
        corr_matrix, annot=True, fmt=".3f", cmap='RdYlGn', center=0, vmin=-1, vmax=1, ax=ax, square= True, linewidths= 0.5
    )
    ax.set_title(f"Daily Return Correlation\n{' vs '.join(tickers_list)}")
    st.pyplot(fig_corr)
    plt.close(fig_corr)

